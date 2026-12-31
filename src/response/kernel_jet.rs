// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `F^{(a)}_P[X]` and `F^{(ab)}_P[X]` — the density-differentiated FROZEN
//! SCC Fock over Jet-valued NUCLEAR geometry (design §2.1 `FrozenJet::fock_p`
//! for tuples containing `R`; design §5 "the matrix form `K^{(R_a)}[X]`";
//! design §10 (the excited-state Hessian) leg (iv); nuclear frozen-Fock derivatives's density-differentiated frozen object).
//!
//! # The object
//!
//! With `K[X] = ∂F/∂P[X]` the SCC kernel (the production
//! `cpscf_analytic_kernel_apply`), the frozen density-differentiated Fock is
//! its geometric derivative at fixed density `P` and fixed density DIRECTION
//! `X`, the descriptors (Mulliken populations, the CN chains, the q-vSZP
//! contraction coefficients) following the geometry through their own
//! chains:
//!
//! ```text
//!   F^{(a)}_P[X]  = ∂/∂R_a ( ∂F/∂P [X] ) |_{P, X},
//!   F^{(ab)}_P[X] = ∂²/∂R_a∂R_b ( ∂F/∂P [X] ) |_{P, X}     (CONV-DERIV: the mixed partial).
//! ```
//!
//! The `s²` slot of the same Jet is the SECOND density derivative,
//! `g^{(α)}[X, X] = ∂^α ∂²F/∂P²[X, X]` — the geometry derivative of the `g`
//! kernel at fixed density and direction that the excited-state Hessian
//! needs (theory §20.2 (b); increment the kernel-Jet second-order slot). It is read off for `|α| ≤ 1`
//! ([`FockPGeometry::g_geometry`]); the Jet-evaluated channels carry it by
//! construction and the hand-expanded exchange adds its `s²` terms
//! explicitly (`kfock(X, S(t), Λ1(t))` and the `(seed(X), X)` λ-adjoint).
//!
//! The `s⁰` slot is the FROZEN Fock itself, `F^{(α)}_frozen = ∂^α F|_P`
//! for `|α| ≤ 2` (the frozen Fock Hessian Jet): every SCC channel's Fock at fixed `P` carried
//! through the geometry Jet, plus the P-independent operator terms the
//! kernel does not need but the Fock does — `H0` and the ACP Hamiltonian
//! `Bᵀ diag(w) B` from the Jet matrix builder, the H0 anisotropy from the
//! frozen functional's block assembly, the degree-1 charge channels
//! (`charge.first_offsite`, `charge.second_reference`) as their
//! s-independent shell potentials, and the exchange's `kfock(P, S(t), Λ0(t))`
//! stage with the `(seed(P), P)` λ-adjoint. `[1, 1]` is the frozen Fock
//! HESSIAN matrix `F^{(ab)}_frozen` the nuclear second-order response pairs
//! read ([`FockPGeometry::frozen_fock`]). In a molecular electric field it
//! includes the geometry derivatives of the shell and atomic dipole maps.
//!
//! # How it is built: the geometry as a Jet, the density direction as one more
//! nilpotent variable
//!
//! Every channel of the SCC Fock is evaluated on the Jet
//! `J = Jet<3, 3, 20>` over the variables `(t_a, t_b, s)`:
//!
//! * `t_a`, `t_b` are the two Cartesian directions, seeded through the
//!   the Jet matrix builder [`CartesianOverlapSeed`] (positions, the q-vSZP contraction
//!   coefficients with their `q_EEQ`/CN chains, exact to second order) and
//!   embedded from the seed's `Jet<2, 2, 6>` by pure re-indexing
//!   (`Jet::remap`, no arithmetic);
//! * `s` seeds the density as `P(s) = P + s·X`. Nothing is linearized by
//!   hand: a channel that is nonlinear in `P` (the third and fourth charge
//!   orders, the first-order onsite switch, the D4 `ζ(q)` weights) is
//!   evaluated as the production potential formula on the Jet-valued charges
//!   `q(t, s)`, and the coefficient of `s¹` IS `∂/∂P[X]` of that channel.
//!
//! The AO overlap `S(t)` comes from the builder ([`materialize`] at
//! `|α| ≤ 2`, `MatrixKind::RawOverlap`) with the VALUE slot taken from the
//! production metric `potential.overlap` (one expression, one metric — the
//! derivative slots of a diagonal regularizer are zero anyway). Every scalar
//! table the Fock reads — `γ2(r, η(CN))`, `τ3`, `μ(CN)`, the repulsion pair
//! kernel and its `α(CN)`, the D4 damping and reference weights, the MFX and
//! BOCORR pair kernels, the AES pair interaction and the AES moment
//! integrals with their per-pair gauge origins — is re-evaluated on the Jet
//! through the `Scalar`-generic value kernels of the first Jet slice–the Jet matrix builder (their `f64`
//! instantiations are the production bodies bit for bit), so the value
//! coefficient of every table reproduces the production table and the
//! derivative coefficients are its exact derivatives. The value
//! coefficients ARE checked against the production tables at construction
//! (a mismatch is an error, not a tolerance).
//!
//! The unified exchange is the one place a matrix-valued production kernel
//! (`kfock_unified`) is called on COEFFICIENT arguments rather than ported:
//! it is linear in the density slot, linear in the kernel tuple
//! `Λ = (g, κ, λ, ri)` and a homogeneous quadratic in `S`, so
//! `kfock(P(s), S(t), Λ(t, s))` expands EXACTLY into a finite sum of
//! production evaluations on Taylor coefficient matrices
//! (`expand_quadratic_in_overlap`) — the same device `taylor_fock.rs`
//! uses at fixed geometry. The λ-response (VSH) channel uses the production
//! bilinear stage-kernel adjoint the same way.
//!
//! # What is asserted, and what is refused
//!
//! * Channels the term registry marks `density_polynomial_degree ≤ 1`
//!   (H0, anisotropy, ACP, the external field, the first-order offsite and
//!   second-order reference branches, the classical terms) have a
//!   `P`-independent Fock and are reported as [`ChannelStatus::ProvenZero`]
//!   with a zero matrix — asserted by the gates, never skipped silently.
//! * An open-shell CELL (the periodic open-shell response), a finite field on a cell (the periodic electric-field response), an
//!   implicit-solvation state on a cell, NN parameter shifts, the legacy
//!   CN-scaled hardness probe and the diagnostic split exchange path are typed
//!   refusals naming their stage. (An open-shell MOLECULE is the per-spin
//!   entry, the open-shell frozen-kernel engine; molecular post-SCF CPCM-X is carried.)
//!
//! # Periodic cells (Γ / BvK supercell, closed shell — the periodic frozen-kernel Jet)
//!
//! On a cell the engine is the same Jet evaluation with every pair loop
//! replaced by the production periodic table it mirrors, taken from the
//! density-Jet frozen functional's helpers (`response::strain_frozen`) over
//! the engine's seeded geometry and the inputs that functional gathers once
//! (`FrozenContext`: the image sets and cutoffs decided on the base cell, the
//! Ewald splitting, the D4 reference tables, the exchange parameters):
//!
//! * the global erf CN is the seed's periodic `cn_h0` leg (value-checked
//!   against the production periodic CN);
//! * `γ2` is `gamma2_jet` (the Ewald long range lifted to the seeded lattice
//!   plus the short-range image difference and the same-atom self term), `τ3`
//!   is `tau3_jet`;
//! * the repulsion matrix is `repulsion_matrix_jet` over the production image
//!   set, the D4 SCF CN is `d4_coordination_jet`, and the D4 potential is the
//!   image walk of `d4srev_pairwise_scf_energy_potential_images` over the
//!   gathered reference tables;
//! * the MFX / BOCORR kernels are `exchange_kernels_jet` (the softmin image
//!   blend on the seeded lattice);
//! * the AES moment blocks are the periodic Jet seed builder's per-pair gauged image
//!   fold (`MomentGauge::AesPairLeft` / `AesPairRight`), and the AES
//!   potentials the periodic Nymand–Linse split
//!   (`aes_atomic_multipole_energy_potential_periodic_jet`);
//! * the operator terms (`S`, `H0`, the ACP projector overlap, the H0
//!   anisotropy) fold their images in the builder and in `aniso_matrix_jet`.
//!
//! Every value slot is still checked against the production PERIODIC table at
//! construction. The periodic analytic `F_R` of `hessian::fock_geometry`
//! builds the AES `aes_mult` / `charge.aes` rows analytically since the periodic AES F_R ledger item
//! closed, and this engine's AES frozen slot agrees with them to
//! round-off (the periodic AES F_R gate G4 in `periodic_gates`). Under the
//! `DIAG_PERIODIC_AES_FR_FD` switch the production rows are the retired FD
//! rows again, and a consumer that combines this engine with legs built on
//! them inherits their provenance, not this engine's.
//!
//! # Normalization
//!
//! Everything read out of the engine goes through [`Jet::derivative`], so
//! [`FockPGeometry::derivative`] hands back mixed partials (`CONV-DERIV`); the
//! pure second derivative `∂²/∂R_a²` is obtained by seeding the SAME
//! direction twice and reading the `(1, 1)` coefficient, which is
//! `e·H·e` with no factor `½` to forget.

use std::sync::OnceLock;

use crate::calculator::GxtbCalculator;
use crate::coordination::{GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_count, d4_erf_en_factor};
use crate::error::{GxtbError, Result};
use crate::formula::charge::{
    first_order_switch, gxtb_effective_coulomb_eta, gxtb_effective_coulomb_gamma,
    harmonic_hubbard_average, v_fourth,
};
use crate::formula::d4srev::{
    D4ElementReferenceTable, D4ReferenceState, d4_dynamic_polarizability_integral,
    d4_screened_inverse_radius, d4srev_pairwise_reference_weight_values,
};
use crate::formula::fock::{
    gbocorr_kernel, gbocorr_pair_prefactor, gbocorr_pair_radius, kfock_energy_stage_seed,
    kfock_stage_kernel_adjoints, kfock_unified, mfx_offsite_gamma_value, mfx_shell_weight,
};
use crate::formula::multipole::aes_atomic_multipole_energy_potential_periodic_jet;
use crate::formula::multipole::{
    AesAtomicMultipoles, aes_atomic_multipole_energy_potential_seeded,
};
use crate::formula::overlap::{ShellFunctions, moment_blocks_shells};
use crate::formula::repulsion::{
    alpha_pair, pair_kernel_value, repulsion_scaled_alpha, repulsion_scaled_zeff,
};
use crate::formula::thirdorder::{TAU3_OFFSITE_DECAY, TAU3_OFFSITE_PREF, TAU3_ONSITE_COEFF};
use crate::integrals::registry::term_registry;
use crate::integrals::{
    AES_MOMENT_POWERS, AES_QUAD_ROWCOL, GeneratedSccPotential, GeneratedScfOptions,
    GeneratedScfState, ShellBasis, charge_second_order_hardness_inputs, charge_shell_active,
    dynamic_ofx_lambda_response_potential, first_order_switch_values,
    required_effective_coulomb_eta,
};
use crate::jet::Jet;
use crate::jet::builder::{
    CartesianOverlapSeed, Direction, JetDirections, JetElementBuilder, MaterializeMask, MatrixKind,
    MomentGauge, SeededGeometry, constant_exponents, materialize, spherical_block,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::GxtbParameterView;
use crate::periodic::ewald::ReciprocalPhase;
use crate::response::perturbation::{Provenance, ResponseContext};
use crate::response::strain_frozen::{
    FrozenContext, aniso_matrix_jet, d4_coordination_jet, exchange_kernels_jet, gamma2_jet,
    gather_aniso_inputs, repulsion_matrix_jet, tau3_jet,
};
use crate::response::taylor_fock::{d4_zeta_derivative_table, switch_derivative_table};

/// The read-out multi-indices of the PAIR object: the two seeded directions
/// to second order, in graded-lex order.
type G = Jet<2, 2, 6>;
/// The working Jet of the pair object `(t_a, t_b, s)`: two geometry
/// directions and the density variable to third order (the coefficient of
/// `t_a t_b s` is the object). The engine itself is const-generic over the
/// working Jet ([`Engine`]); this is one of its two instantiations.
type Pair = Jet<3, 3, 20>;
/// The working Jet of the single-direction TAYLOR object (arbitrary-order response nuclear
/// directions, [`FrozenKernelJet::fock_taylor_along`]): one geometry
/// direction to fourth order, the density a polynomial in the same variable.
type Line = Jet<1, 4, 5>;

/// The seed multi-indices whose `s²` slot lies inside the working truncation
/// (total order 3): `|α| ≤ 1`.
const SECOND_DENSITY_INDEX: [[u8; 2]; 3] = [[0, 0], [1, 0], [0, 1]];

/// The repulsion kernel-matrix cutoff of the production builder
/// (`cycle_build`: `repulsion_matrix(..., 50.0)`; mirrors
/// `hessian::fock_geometry` and `response::kernel_geometry`).
const REPULSION_MATRIX_CUTOFF: f64 = 50.0;

/// The D4 SCF reference-pair weight cutoff of
/// `formula::d4srev::d4srev_pairwise_scf_energy_potential`.
const D4_GWCUT: f64 = 1.0e-7;

/// The plain-erf D4 SCF coordination number's steepness and cutoff
/// (`charge_stage`: `d4_erf_coordination_numbers(.., 7.5, 40.0)`).
const D4_SCF_CN_STEEPNESS: f64 = 7.5;
const D4_SCF_CN_CUTOFF: f64 = 40.0;

/// The first-order IPEA CN shift constants of `parameters::shell_ipea`
/// (`√(CN + ε) − δ`); the values are pinned against the production `μ`
/// table at construction, so a drift there is an error here.
const FIRST_ORDER_CN_EPS: f64 = 1.0e-12;
const FIRST_ORDER_CN_OFFSET: f64 = 1.0e-6;

/// The AES dipole-kernel scale chain `S_mu(A) = 1 + s_A(√(CN_A + ε) − δ)`
/// (`aes_dipole_kernel_scale_from_cn`; pinned against the stored
/// `dipole_kernel_scale` at construction).
const AES_SMU_CN_EPS: f64 = 1.0e-12;
const AES_SMU_CN_OFFSET: f64 = 1.0e-6;

/// Relative tolerance of the value-slot checks (a Jet's value coefficient
/// against the production table it must reproduce).
const VALUE_CHECK_TOL: f64 = 1.0e-11;

// ---------------------------------------------------------------------------
// Working-Jet helpers (const-generic over the working Jet)
// ---------------------------------------------------------------------------

/// The monomial `t^α` of the working Jet at coefficient position `index`
/// (Taylor coefficient 1 there, zero elsewhere).
fn monomial_at<const D: usize, const ORDER: usize, const N: usize>(
    index: usize,
) -> Jet<D, ORDER, N> {
    let mut c = [0.0; N];
    c[index] = 1.0;
    Jet::from_taylor(c)
}

/// The total degree `|α|` of coefficient position `index`.
fn degree_at<const D: usize, const ORDER: usize, const N: usize>(index: usize) -> usize {
    Jet::<D, ORDER, N>::MULTI_INDEX[index]
        .iter()
        .map(|&k| k as usize)
        .sum()
}

/// The coefficient position of `α_i + α_j`, or `None` when the product
/// leaves the truncation.
fn product_at<const D: usize, const ORDER: usize, const N: usize>(
    i: usize,
    j: usize,
) -> Option<usize> {
    let p = Jet::<D, ORDER, N>::PRODUCT_REF[i][j];
    (p != u16::MAX).then_some(p as usize)
}

/// A working Jet from a sparse Taylor coefficient list `(position, c_α)`.
fn jet_from_entries<const D: usize, const ORDER: usize, const N: usize>(
    entries: impl IntoIterator<Item = (usize, f64)>,
) -> Jet<D, ORDER, N> {
    let mut c = [0.0; N];
    for (index, value) in entries {
        c[index] = value;
    }
    Jet::from_taylor(c)
}

/// `S'(Q(t))` — the first derivative of the first-order onsite switch at the
/// Jet-valued charge: the closed-form derivative table
/// ([`switch_derivative_table`], gated against the `Jet1x4` evaluation of the
/// value path and the hand-written derivatives) composed with the Jet by the
/// nilpotent Horner scheme ([`Jet::compose_table`]). This replaces the
/// lifted-Jet argument trick (the same model function on a Jet one variable
/// and one order up), which the `ORDER ≤ 4` truncation of design §1.1 forbids
/// at fourth order.
fn switch_prime<const D: usize, const ORDER: usize, const N: usize>(
    q: Jet<D, ORDER, N>,
    kdis: f64,
    kx: f64,
    ks: f64,
) -> Jet<D, ORDER, N> {
    let table = switch_derivative_table(q.value(), kdis, kx, ks, ORDER + 1);
    q.compose_table(&table[1..])
}

/// `ζ'(q(t))` — the first derivative of one D4 reference state's tanh charge
/// scaling at the Jet-valued charge ([`d4_zeta_derivative_table`] composed
/// with the Jet, as [`switch_prime`]).
fn zeta_prime<const D: usize, const ORDER: usize, const N: usize>(
    q: Jet<D, ORDER, N>,
    state: &D4ReferenceState,
) -> Jet<D, ORDER, N> {
    let table = d4_zeta_derivative_table(
        q.value(),
        state.charge,
        state.weight.a0,
        state.weight.a1,
        state.weight.x0,
        state.weight.k,
        ORDER + 1,
    );
    q.compose_table(&table[1..])
}

/// The Jet-valued pair distance `|r_i − r_j|` in the production operation
/// order (`shell_distance`, `Molecule::distance`: the squares summed from
/// `0.0` in axis order, then `sqrt`).
fn distance<const D: usize, const ORDER: usize, const N: usize>(
    ri: &[Jet<D, ORDER, N>; 3],
    rj: &[Jet<D, ORDER, N>; 3],
) -> Jet<D, ORDER, N> {
    let d = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

// ---------------------------------------------------------------------------
// A square matrix of working Jets
// ---------------------------------------------------------------------------

/// An `n × n` matrix of working Jets (row-major).
struct JetMat<const D: usize, const ORDER: usize, const N: usize> {
    n: usize,
    data: Vec<Jet<D, ORDER, N>>,
}

impl<const D: usize, const ORDER: usize, const N: usize> JetMat<D, ORDER, N> {
    fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![Jet::constant(0.0); n * n],
        }
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> Jet<D, ORDER, N> {
        self.data[i * self.n + j]
    }

    #[inline]
    fn at_mut(&mut self, i: usize, j: usize) -> &mut Jet<D, ORDER, N> {
        &mut self.data[i * self.n + j]
    }

    /// The Taylor coefficient matrix `c_α` at coefficient position `index`.
    fn taylor_matrix(&self, index: usize) -> Matrix {
        let mut out = Matrix::zeros(self.n, self.n);
        for i in 0..self.n {
            for j in 0..self.n {
                out[(i, j)] = self.at(i, j).taylor_coefficients()[index];
            }
        }
        out
    }

    /// The derivative matrix `∂^α = α!·c_α` at coefficient position `index`
    /// (`CONV-DERIV`).
    fn derivative_matrix(&self, index: usize) -> Matrix {
        self.taylor_matrix(index)
            .scaled(Jet::<D, ORDER, N>::FACTORIAL[index])
    }

    /// Elementwise `self += other`.
    fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += *b;
        }
    }

    /// `scale · self` as a new matrix.
    fn clone_scaled(&self, scale: f64) -> Self {
        Self {
            n: self.n,
            data: self.data.iter().map(|jet| *jet * scale).collect(),
        }
    }

    /// Zero every coefficient of total degree above `degree` (the geometry
    /// legs of a table seed are exact only to `driver_order`; the slots above
    /// it are never read, and this keeps them out of every sum).
    fn truncate_degree(&mut self, degree: usize) {
        let drop: Vec<bool> = (0..N)
            .map(|k| degree_at::<D, ORDER, N>(k) > degree)
            .collect();
        if !drop.iter().any(|d| *d) {
            return;
        }
        for jet in self.data.iter_mut() {
            let mut c = *jet.taylor_coefficients();
            for (k, dropped) in drop.iter().enumerate() {
                if *dropped {
                    c[k] = 0.0;
                }
            }
            *jet = Jet::from_taylor(c);
        }
    }
}

/// The Jet-valued charge AO map of every SCC shell potential
/// (`scf::add_shell_potential_to_ao_with_sign`):
/// `F_μν += sign · ½ (v_{sh(μ)} + v_{sh(ν)}) S_μν`.
fn shell_potential_to_ao<const D: usize, const ORDER: usize, const N: usize>(
    fock: &mut JetMat<D, ORDER, N>,
    overlap: &JetMat<D, ORDER, N>,
    ao_shell: &[usize],
    v: &[Jet<D, ORDER, N>],
    sign: f64,
) {
    let n = fock.n;
    for mu in 0..n {
        let v_mu = v[ao_shell[mu]];
        for nu in 0..n {
            let term = (v_mu + v[ao_shell[nu]]) * overlap.at(mu, nu) * (sign * 0.5);
            *fock.at_mut(mu, nu) += term;
        }
    }
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// How one registry channel entered the object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChannelStatus {
    /// Evaluated on the Jet; the matrices carry its derivatives.
    Computed,
    /// Identically zero by a stated property of the model (a `P`-independent
    /// operator, a closed-shell reference, …); the matrices are zero and the
    /// gates assert it.
    ProvenZero(&'static str),
    /// Evaluated as part of another channel's block (the unified exchange
    /// carries MFX, BOCORR and OFX in one production stage); the matrices
    /// are zero here and live on the named channel.
    FoldedInto(&'static str),
    /// The term is switched off in this state (its tables are absent); the
    /// matrices are zero.
    Inactive,
}

/// One registry channel's contribution.
#[derive(Clone, Debug)]
pub struct ChannelFockP {
    /// The registry id (`TermDescriptor::id`).
    pub id: &'static str,
    /// How the channel entered.
    pub status: ChannelStatus,
    /// `∂^α F^{(·)}_P[X]` per seed multi-index (see
    /// [`FockPGeometry::multi_index`]).
    pub derivatives: Vec<Matrix>,
    /// `∂^α ∂²_s F = g^{(α)}[X, X]` — the SECOND density derivative of the
    /// channel Fock along `X` (the `s²` slot of the working Jet), per
    /// multi-index of [`FockPGeometry::second_density_index`] (the kernel-Jet second-order slot).
    pub second_density: Vec<Matrix>,
    /// `∂^α F|_P` — the channel's FROZEN Fock and its geometry derivatives
    /// (the `s⁰` slot), per multi-index of [`FockPGeometry::multi_index`]
    /// (the frozen Fock Hessian Jet). Non-zero for the operator channels the kernel classifies as
    /// `ProvenZero`.
    pub frozen: Vec<Matrix>,
}

/// `F^{(α)}_P[X]` for every multi-index `α` over the two seeded directions,
/// per channel and summed.
#[derive(Clone, Debug)]
pub struct FockPGeometry {
    /// The seed multi-indices in graded-lex order:
    /// `[0,0], [1,0], [0,1], [2,0], [1,1], [0,2]`.
    pub multi_index: Vec<[u8; 2]>,
    /// Per registry channel, in registry order.
    pub channels: Vec<ChannelFockP>,
    /// The sum over channels, per multi-index.
    pub total: Vec<Matrix>,
    /// The seed multi-indices of the `s²` read-out: `[0,0], [1,0], [0,1]`
    /// (the working Jet is third order, so `[1,1]` with `s²` lies outside
    /// the truncation).
    pub second_density_index: Vec<[u8; 2]>,
    /// `g^{(α)}[X, X] = ∂^α ∂²F/∂P²[X, X]` summed over channels, per
    /// multi-index of `second_density_index` — the geometry derivative of
    /// the `g` kernel at fixed density and direction (theory §20.2 (b),
    /// The kernel-Jet second-order slot). `[0,0]` is `g[X, X]` itself (`restricted_g_bilinear(X, X)`).
    pub total_second_density: Vec<Matrix>,
    /// `F^{(α)}_frozen = ∂^α F|_P` summed over channels, per multi-index of
    /// `multi_index` (the frozen Fock Hessian Jet): `[0,0]` is the converged Fock, `[1,0]` the
    /// frozen Fock geometry column `F_R`, `[1,1]` the frozen Fock HESSIAN
    /// matrix. `None` when [`Self::frozen_refusal`] names why.
    pub total_frozen: Option<Vec<Matrix>>,
    /// Why the frozen slot was not built, if absent.
    pub frozen_refusal: Option<String>,
    /// `S^{(ab)}` — the metric's `[1, 1]` derivative over the two seeded
    /// directions (the same builder fold the engine's Jet metric comes
    /// from), `None` when the seed carries no second-order metric.
    pub overlap_ab: Option<Matrix>,
    /// Always [`Provenance::Analytic`]; carried so a consumer can require it.
    pub provenance: Provenance,
}

impl FockPGeometry {
    /// `∂^α ∂_s F` for the seed multi-index `α` (`[1,0]` is `F^{(a)}_P[X]`,
    /// `[1,1]` is `F^{(ab)}_P[X]`, `[0,0]` is the kernel action `K[X]`
    /// itself), or `None` for a multi-index outside the truncation.
    pub fn derivative(&self, alpha: [u8; 2]) -> Option<&Matrix> {
        let index = self.multi_index.iter().position(|a| *a == alpha)?;
        self.total.get(index)
    }

    /// `g^{(α)}[X, X]` for `α ∈ {[0,0], [1,0], [0,1]}` (the `s²` slot), or
    /// `None` for a multi-index outside the truncation.
    pub fn g_geometry(&self, alpha: [u8; 2]) -> Option<&Matrix> {
        let index = self.second_density_index.iter().position(|a| *a == alpha)?;
        self.total_second_density.get(index)
    }

    /// `F^{(α)}_frozen` for a seed multi-index (the frozen Fock Hessian Jet).
    ///
    /// # Errors
    /// The frozen slot's refusal, or a multi-index
    /// outside the seed truncation.
    pub fn frozen_fock(&self, alpha: [u8; 2]) -> Result<&Matrix> {
        let slices = match (&self.total_frozen, &self.frozen_refusal) {
            (Some(slices), _) => slices,
            (None, Some(reason)) => {
                return Err(GxtbError::NotImplemented {
                    feature: format!("the frozen Fock slot of the frozen-kernel Jet: {reason}"),
                    stage: "the frozen Fock Hessian Jet (theory §20.6; design §5 F^{(ab)}_frozen)"
                        .to_string(),
                });
            }
            (None, None) => {
                return Err(GxtbError::InvalidInput(
                    "frozen kernel Jet: the frozen slot is absent without a reason".to_string(),
                ));
            }
        };
        let index = self
            .multi_index
            .iter()
            .position(|a| *a == alpha)
            .ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "frozen kernel Jet: multi-index {alpha:?} is outside the seed truncation"
                ))
            })?;
        slices.get(index).ok_or_else(|| {
            GxtbError::InvalidInput("frozen kernel Jet: frozen slice missing".to_string())
        })
    }

    /// The channel with the given registry id.
    pub fn channel(&self, id: &str) -> Option<&ChannelFockP> {
        self.channels.iter().find(|channel| channel.id == id)
    }
}

/// The Taylor coefficients of the SCC Fock along ONE nuclear pattern with a
/// polynomial density, `F[P(t); R(t)] = Σ_k t^k F_k` (arbitrary-order response nuclear
/// directions, design §4b; [`FrozenKernelJet::fock_taylor_along`]).
#[derive(Clone, Debug)]
pub struct FockTaylor {
    /// The order `n` of the expansion (`1..=4`).
    pub order: usize,
    /// `F_k` for `k = 0..=order`, TAYLOR-normalized (`CONV-TAYLOR`; the
    /// `k!` conversion to `∂^k F` is the reader's). `F_0` is the converged
    /// Fock rebuilt on the Jet.
    pub fock: Vec<Matrix>,
    /// `S_k` for `k = 0..=order`, Taylor-normalized; `S_0` is the production
    /// metric.
    pub overlap: Vec<Matrix>,
    /// Per registry channel: id, how it entered, and its `F_k` list when it
    /// has one (`None` for a channel the engine classified without a Jet).
    pub channels: Vec<(&'static str, ChannelStatus, Option<Vec<Matrix>>)>,
    /// Always [`Provenance::Analytic`].
    pub provenance: Provenance,
}

pub(super) struct SpinFockTaylor {
    /// Each coefficient contains the alpha and beta AO Fock matrices.
    pub fock: Vec<[Matrix; 2]>,
    /// Taylor coefficients of the common AO metric.
    pub overlap: Vec<Matrix>,
}

/// The third-order FROZEN objects of three nuclear directions
/// ([`FrozenKernelJet::frozen_triple`]): `F^{(abc)}_frozen = ∂³F/∂t_a∂t_b∂t_c|_P`
/// and `S^{(abc)}` in the AO basis (mixed partials, `CONV-DERIV`).
#[derive(Clone, Debug)]
pub struct FrozenTriple {
    /// `F^{(abc)}_frozen`.
    pub fock: Matrix,
    /// `S^{(abc)}`.
    pub overlap: Matrix,
    /// Always [`Provenance::Analytic`].
    pub provenance: Provenance,
}

/// One registry channel's whole working Jet, or its classification.
struct EngineChannel<const D: usize, const ORDER: usize, const N: usize> {
    id: &'static str,
    status: ChannelStatus,
    /// The channel's Jet-valued Fock (every slot), `None` when the channel
    /// contributes nothing at any slot (an inactive term, a term folded into
    /// another channel, an operator term with no Fock). On an open shell
    /// this is the α Fock.
    jet: Option<JetMat<D, ORDER, N>>,
    /// The β Fock of a channel whose two spin Focks differ (the unified
    /// exchange, its λ-response, the spin channel); `None` when the β Fock
    /// is `jet` itself or on a closed shell.
    jet_beta: Option<JetMat<D, ORDER, N>>,
}

/// Output of one kernel evaluation: channel Jets, their sum and the metric's
/// Taylor coefficients.
struct EngineOutput<const D: usize, const ORDER: usize, const N: usize> {
    channels: Vec<EngineChannel<D, ORDER, N>>,
    /// The Fock Jet (the α Fock on an open shell).
    total: JetMat<D, ORDER, N>,
    /// The β Fock Jet on an open shell.
    total_beta: Option<JetMat<D, ORDER, N>>,
    /// `(position, S_α)`, Taylor-normalized, at the geometry-only positions
    /// the seed is exact at (position 0 = the production metric).
    overlap_taylor: Vec<(usize, Matrix)>,
}

// ---------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------

/// `F(t) − F(0) = t·line` on the one-direction working Jet, `None` when the
/// line leaves the field alone.
pub(super) fn field_along_line(line: [f64; 3]) -> Option<[Jet<1, 4, 5>; 3]> {
    line.iter()
        .any(|v| *v != 0.0)
        .then(|| line.map(|v| Jet::variable(0.0, 0) * v))
}

/// Whether any Taylor coefficient of a Jet is nonzero.
fn is_live<const D: usize, const O: usize, const N: usize>(value: &Jet<D, O, N>) -> bool {
    value.taylor_coefficients().iter().any(|v| *v != 0.0)
}

/// The frozen-kernel engine of a converged state: a molecule (closed or open
/// shell) or a closed-shell periodic cell (the periodic frozen-kernel Jet, module docs).
///
/// Built once per state (the Jet matrix builder seed — an EEQ solve plus the `d²q` /
/// `d²CN` tables — is built lazily and shared across every direction pair);
/// each call to [`FrozenKernelJet::fock_p_directions`] seeds two directions
/// and evaluates every channel.
pub struct FrozenKernelJet<'a> {
    calculator: &'a GxtbCalculator,
    molecule: &'a Molecule,
    options: &'a GeneratedScfOptions,
    generated: &'a GeneratedScfState,
    density: &'a Matrix,
    seed: OnceLock<CartesianOverlapSeed>,
    /// A seed built elsewhere for the same inputs and lent to this engine
    /// ([`Self::with_seed`]); takes precedence over the lazy one.
    shared_seed: Option<&'a CartesianOverlapSeed>,
    /// The periodic frozen-kernel Jet: on a periodic cell, the density-Jet frozen functional's gathered
    /// inputs (the image sets, the Ewald splitting and the per-sector tables
    /// of the production periodic builders), built lazily once; its seed is
    /// this engine's seed unless one is lent. Never built for a molecule.
    context: OnceLock<FrozenContext<'a>>,
    /// `dF/dt` of the uniform electric field along the one-direction Taylor
    /// lines ([`Self::with_field_line`]); zero on a purely nuclear line.
    field_line: [f64; 3],
}

impl<'a> FrozenKernelJet<'a> {
    /// The engine over the parts of a converged state.
    pub fn new(
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        options: &'a GeneratedScfOptions,
        generated: &'a GeneratedScfState,
        density: &'a Matrix,
    ) -> Self {
        Self {
            calculator,
            molecule,
            options,
            generated,
            density,
            seed: OnceLock::new(),
            shared_seed: None,
            context: OnceLock::new(),
            field_line: [0.0; 3],
        }
    }

    /// The engine over a [`ResponseContext`].
    pub fn from_context(context: &ResponseContext<'a>) -> Self {
        Self::new(
            context.calculator,
            context.molecule,
            context.options,
            context.state,
            context.density,
        )
    }

    /// Lend a Jet matrix builder seed built elsewhere for the same (parameters,
    /// molecule, options) — the arbitrary-order response nuclear source builds one engine per
    /// order and shares one seed across them (the seed is the same pure
    /// function of the inputs either way).
    pub(crate) fn with_seed(mut self, seed: &'a CartesianOverlapSeed) -> Self {
        self.shared_seed = Some(seed);
        self
    }

    /// Let the uniform field move as `F(t) = F + t·line` along the
    /// one-direction Taylor evaluations, together with the pattern. Its
    /// operator depends on the geometry, so a line through both variables
    /// carries every mixed field and nuclear derivative.
    pub(crate) fn with_field_line(mut self, line: [f64; 3]) -> Self {
        self.field_line = line;
        self
    }

    /// The Route-A seed of `R(t) = R + t·pattern`, `F(t) = F + t·line`.
    fn line_geometry(
        &self,
        pattern: &[[f64; 3]],
        order: usize,
    ) -> Result<SeededGeometry<Jet<1, 4, 5>>> {
        let dirs = JetDirections::new(vec![Direction::Cartesian(pattern.to_vec())], order)?;
        let mut geometry = self.seed()?.seed_route_a::<1, 4, 5>(&dirs)?;
        geometry.field = field_along_line(self.field_line);
        Ok(geometry)
    }

    /// The Jet matrix builder seed: the lent one, else (on a cell) the periodic
    /// context's, else the lazily-built one.
    fn seed(&self) -> Result<&CartesianOverlapSeed> {
        if let Some(seed) = self.shared_seed {
            return Ok(seed);
        }
        if let Some(context) = self.periodic_context()? {
            return Ok(context.seed());
        }
        if let Some(seed) = self.seed.get() {
            return Ok(seed);
        }
        let built =
            CartesianOverlapSeed::build(self.calculator.parameters(), self.molecule, self.options)?;
        // A benign race builds twice and keeps the first; both are the same
        // pure function of (parameters, molecule, options).
        let _ = self.seed.set(built);
        Ok(self.seed.get().expect("the seed was just installed"))
    }

    /// The periodic frozen-kernel Jet: the periodic kernel tables of a cell — the density-Jet frozen
    /// functional's gathered inputs (`strain_frozen::FrozenContext`: the
    /// production image sets and cutoffs, the Ewald splitting, the D4 and
    /// exchange tables) — built once; `None` for a molecule, whose channels
    /// keep their home-cell pair loops.
    fn periodic_context(&self) -> Result<Option<&FrozenContext<'a>>> {
        if self.molecule.cell().is_none() {
            return Ok(None);
        }
        if let Some(context) = self.context.get() {
            return Ok(Some(context));
        }
        let built = FrozenContext::gather(
            self.calculator,
            self.molecule,
            self.options,
            self.generated,
            self.density,
        )?;
        // A benign race gathers twice and keeps the first; both are the same
        // pure function of the converged state.
        let _ = self.context.set(built);
        Ok(Some(
            self.context
                .get()
                .expect("the periodic context was just installed"),
        ))
    }

    /// The density-Jet frozen functional's gathered inputs for a MOLECULE
    /// (the generic frozen-energy engine), built once — read by the exchange channel when a path
    /// direction seeds its kernels. On a cell this is the periodic context.
    fn molecular_context(&self) -> Result<&FrozenContext<'a>> {
        if let Some(context) = self.context.get() {
            return Ok(context);
        }
        let built = FrozenContext::gather(
            self.calculator,
            self.molecule,
            self.options,
            self.generated,
            self.density,
        )?;
        let _ = self.context.set(built);
        Ok(self.context.get().expect("the context was just installed"))
    }

    /// The first-order FROZEN Fock and metric along a PATH direction: the
    /// nuclei move along `pattern` and every NN parameter slot listed in
    /// `increments` moves with the same Jet variable at its first-order rate
    /// (`(class, slot, rate)` in the seed's convention — ADDITIVE classes the
    /// parameter's own rate, MULTIPLICATIVE ones the log rate). Returns
    /// `(F^{(c)}, S^{(c)}) = (dF/dt|_P, dS/dt)` at `t = 0`.
    ///
    /// This is the right-hand side of the NN-xTB nuclear response: along the
    /// network's path `c_a` (`R_a` moves and `Δp(R)` follows) the CPSCF needs
    /// the TOTAL first-order Fock and metric, which is the geometric `F^{(R)}`
    /// plus every parameter channel — obtained here in one evaluation.
    ///
    /// # Errors
    /// Anything [`Self::refuse_unsupported`] refuses; a pattern of the wrong
    /// length or a class the Route-A seed cannot place.
    pub(crate) fn fock_first_order_along_path(
        &self,
        pattern: &[[f64; 3]],
        increments: &[(&'static str, usize, f64)],
    ) -> Result<(Matrix, Matrix)> {
        let (fock, _, overlap) = self.path_first_order(pattern, increments, false)?;
        Ok((fock, overlap))
    }

    /// Per-spin frozen Focks and the shared metric along a joint nuclear
    /// and parameter path. Both spin channels carry the same parameter
    /// seeds, including the additive `spin_scale` seed.
    pub(crate) fn spin_focks_first_order_along_path(
        &self,
        pattern: &[[f64; 3]],
        increments: &[(&'static str, usize, f64)],
    ) -> Result<(Matrix, Matrix, Matrix)> {
        let (alpha, beta, overlap) = self.path_first_order(pattern, increments, true)?;
        let beta = beta.ok_or_else(|| {
            GxtbError::InvalidInput("the spin path engine returned no beta Fock".into())
        })?;
        Ok((alpha, beta, overlap))
    }

    /// Per-spin frozen first-order Focks and the metric along ONE seeded
    /// direction of any kind the Route-A seed places — in particular an
    /// ENGINEERING Voigt strain amplitude (`Direction::Strain`, the
    /// `CONV-VOIGT` registry of `quartic_force::slot_direction`): the
    /// unrestricted `F^{(ε)}_σ` (every channel of the production per-spin
    /// Fock, the magnetization channel included, on the same working Jet as
    /// the nuclear entry) and `S^{(ε)}`. Returns `(F_α, F_β, S)`.
    ///
    /// # Errors
    /// Anything [`Self::refuse_unsupported`] refuses on the per-spin entry; a
    /// direction the Route-A seed cannot place.
    pub(crate) fn spin_focks_first_order_along_direction(
        &self,
        direction: &Direction,
    ) -> Result<(Matrix, Matrix, Matrix)> {
        let (alpha, beta, overlap) = self.path_first_order_direction(direction.clone(), &[], true)?;
        let beta = beta.ok_or_else(|| {
            GxtbError::InvalidInput("the spin path engine returned no beta Fock".into())
        })?;
        Ok((alpha, beta, overlap))
    }

    /// The frozen first-order Fock of a closed shell along one seeded
    /// direction of any kind ([`Self::spin_focks_first_order_along_direction`]
    /// for each spin).
    pub(crate) fn fock_first_order_along_direction(&self, direction: &Direction) -> Result<Matrix> {
        let (fock, _, _) = self.path_first_order_direction(direction.clone(), &[], false)?;
        Ok(fock)
    }

    fn path_first_order(
        &self,
        pattern: &[[f64; 3]],
        increments: &[(&'static str, usize, f64)],
        spin: bool,
    ) -> Result<(Matrix, Option<Matrix>, Matrix)> {
        let nat = self.molecule.len();
        if pattern.len() != nat {
            self.refuse_unsupported(spin)?;
            return Err(GxtbError::DimensionMismatch {
                context: "frozen kernel Jet: path pattern".to_string(),
                expected: format!("{nat} atom displacements"),
                actual: format!("{} atom displacements", pattern.len()),
            });
        }
        self.path_first_order_direction(Direction::Cartesian(pattern.to_vec()), increments, spin)
    }

    fn path_first_order_direction(
        &self,
        direction: Direction,
        increments: &[(&'static str, usize, f64)],
        spin: bool,
    ) -> Result<(Matrix, Option<Matrix>, Matrix)> {
        self.refuse_unsupported(spin)?;
        let seed = self.seed()?;
        let dirs = JetDirections::new(vec![direction], 1)?;
        let extra: Vec<(&'static str, usize, Jet<1, 1, 2>)> = increments
            .iter()
            .filter(|(_, _, rate)| *rate != 0.0)
            .map(|&(class, slot, rate)| (class, slot, Jet::<1, 1, 2>::variable(0.0, 0) * rate))
            .collect();
        let geometry = seed.seed_route_a_with_parameters::<1, 1, 2>(&dirs, &extra)?;
        let mut engine = if spin {
            let state = &self.generated.electronic_state;
            Engine::<1, 1, 2>::build_with_spin(
                self,
                geometry,
                &[true],
                &[(
                    0,
                    state.alpha_density.as_ref().expect("checked spin density"),
                )],
                &[(
                    0,
                    state.beta_density.as_ref().expect("checked spin density"),
                )],
                1,
            )?
        } else {
            Engine::<1, 1, 2>::build(self, geometry, &[true], &[(0, self.density)], 1)?
        };
        // The seed's CN carries the covalent-radius parameter leg; its value
        // slot was checked against the production CN in `build`.
        engine.cn = engine.geometry.cn_h0.clone();
        let output = engine.evaluate()?;
        let position = Jet::<1, 1, 2>::index_of(&[1]).expect("order 1");
        let fock = output.total.taylor_matrix(position);
        let beta = output
            .total_beta
            .as_ref()
            .map(|matrix| matrix.taylor_matrix(position));
        let nao = self.density.nrows();
        let overlap = output
            .overlap_taylor
            .iter()
            .find(|(p, _)| *p == position)
            .map(|(_, m)| m.clone())
            .unwrap_or_else(|| Matrix::zeros(nao, nao));
        Ok((fock, beta, overlap))
    }

    /// The typed refusals of this engine, checked before any work.
    fn refuse_unsupported(&self, spin: bool) -> Result<()> {
        let state = &self.generated.electronic_state;
        let open_shell = self.generated.unrestricted_scf.is_some()
            || state.alpha_density.is_some()
            || state.beta_density.is_some();
        if self.molecule.cell().is_some() {
            // The periodic frozen-kernel Jet lifts the closed-shell Γ cell: every channel reads the
            // periodic kernel tables of `periodic_context`. the periodic open-shell response
            // lifts the OPEN-SHELL cell on the per-spin entry: the spin-free
            // channels read the same tables on the total density, the
            // unified exchange evaluates its (periodic) kernel on each spin
            // density, and the spin-polarization channel `±(W m)` is on-site
            // (no image sum) on the Mulliken magnetization of the seeded
            // periodic metric — gated in `periodic_gates` against the
            // production periodic UCPHF kernel, the periodic per-spin `F_R`
            // and the open-shell density-Jet functional on the same cell.
            // What stays refused is named here, before any work.
            let field = self
                .options
                .electric_field
                .is_some_and(|field| field.iter().any(|component| *component != 0.0))
                || self.generated.scc_potential.electric_field.is_some();
            if field {
                return Err(GxtbError::NotImplemented {
                    feature: "the density-differentiated frozen Fock on a periodic cell under a \
                              finite external electric field (the uniform field under PBC is a \
                              d/dk perturbation; the molecular −F·R_A channel is not defined)"
                        .to_string(),
                    stage: "the periodic electric-field response (design §6)".to_string(),
                });
            }
            if self.options.solvation.is_some()
                || self.generated.scc_potential.solvation_state.is_some()
            {
                return Err(GxtbError::NotImplemented {
                    feature: "the density-differentiated frozen Fock on a periodic cell with \
                              implicit solvation (the molecular solvation operators have no \
                              periodic form here)"
                        .to_string(),
                    stage: "the generic solvation value paths / design §11b (implicit solvation at all orders)".to_string(),
                });
            }
        }
        // The head's features move with the nuclei; only shifts that follow the
        // geometry say how.
        if self.options.nn_path().is_none() {
            self.generated
                .scc_potential
                .refuse_density_head("a frozen kernel Jet")?;
        }
        if open_shell && !spin {
            return Err(GxtbError::InvalidInput(
                "frozen kernel Jet: an OPEN-SHELL reference takes the per-spin entry \
                 (`fock_p_directions_unrestricted`); the closed-shell entry would read a \
                 single density where the state carries two"
                    .to_string(),
            ));
        }
        if spin && !(state.alpha_density.is_some() && state.beta_density.is_some()) {
            return Err(GxtbError::InvalidInput(
                "frozen kernel Jet: the per-spin entry needs an open-shell reference with \
                 both spin densities"
                    .to_string(),
            ));
        }
        // The ONE solvation configuration this engine carries is the
        // post-SCF CPCM-X mode, whose SCF holds the conductor core alone: that
        // core is the `solvation.alpb` channel below. ALPB, the finite-ε CPCM
        // core and the self-consistent CPCM-X state (whose restoring term is
        // not a Jet of the density here) keep the typed refusal.
        if self.generated.scc_potential.solvation_state.is_some()
            && !crate::solvation::quadratic_jet::supported(self.options.solvation.as_ref())
        {
            return Err(GxtbError::NotImplemented {
                feature: "the density-differentiated frozen Fock with implicit solvation (the \
                          ALPB / CPCM-X operator's geometry Jet; its frozen F_R row is still a \
                          finite-difference row in hessian::fock_geometry)"
                    .to_string(),
                stage: "the generic solvation value paths / design §11b (implicit solvation at all orders)".to_string(),
            });
        }
        // NN-xTB shifts: every value slot reads the SHIFTED view (`view`), and
        // the parameter seeds of a path direction reach every channel that
        // reads a trained table (`shell_hardness`, the third-order `γ3`, the
        // repulsion scales, the AES dipole-kernel scale, the exchange
        // kernels, and — through the seed's own builder — the H0 levels, the
        // exponents, the basis charges and the covalent radii).
        if self.options.include_second_order_hubbard_cn_scaling {
            return Err(GxtbError::NotImplemented {
                feature: "the density-differentiated frozen Fock with the legacy CN-scaled \
                          hardness table expansion (an analysis-only probe with no \
                          Scalar-generic value kernel)"
                    .to_string(),
                stage: "the generic charge value paths (design §1.3: the effective-Coulomb hardness kernels)".to_string(),
            });
        }
        Ok(())
    }

    /// `F^{(α)}_P[X]` for the two Cartesian displacement patterns `dir_a`,
    /// `dir_b` (one 3-vector per atom each) and the symmetric density
    /// direction `x`.
    ///
    /// Seeding the same pattern twice reads `∂²/∂R_a²` off the `[1, 1]`
    /// slot; a unit pattern on one coordinate reads the plain partials.
    ///
    /// # Errors
    /// A refusal of `refuse_unsupported` (an open shell or a field on a cell,
    /// an open shell on this entry,
    /// solvation, NN shifts, the legacy hardness probe); a non-symmetric or
    /// mis-shaped `x`; a pattern of the wrong length; a builder failure; a
    /// value-slot check that does not reproduce the production table.
    pub fn fock_p_directions(
        &self,
        dir_a: &[[f64; 3]],
        dir_b: &[[f64; 3]],
        x: &Matrix,
    ) -> Result<FockPGeometry> {
        let nat = self.molecule.len();
        for (label, dir) in [("a", dir_a), ("b", dir_b)] {
            if dir.len() != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("frozen kernel Jet: direction {label}"),
                    expected: format!("{nat} atom displacements"),
                    actual: format!("{} atom displacements", dir.len()),
                });
            }
        }
        self.fock_p_seeded_directions(
            &Direction::Cartesian(dir_a.to_vec()),
            &Direction::Cartesian(dir_b.to_vec()),
            x,
        )
    }

    /// [`Self::fock_p_directions`] for ANY pair of seed directions, including
    /// [`Direction::Strain`] (analytic fourth-order elastic constants).
    ///
    /// This is the one body; the Cartesian entry above wraps its patterns and
    /// calls it. The direction only ever reaches the seed, which already
    /// dispatches on the variant (`jet::seed::Direction::tangent` turns a
    /// strain into the affine `δr = ε·r` tangent and the matching lattice
    /// tangent), so nothing downstream distinguishes the two: the engine sees
    /// a seeded geometry either way.
    ///
    /// That is what makes the fourth-order STRAIN objects reachable. The
    /// `2n+2` quartic engine needs, per strain pair, exactly the three things
    /// [`FockPGeometry`] already carries — `F^{(ε_I ε_J)}_frozen` in
    /// [`FockPGeometry::total_frozen`]'s `[1,1]` slot, `S^{(ε_I ε_J)}` in
    /// [`FockPGeometry::overlap_ab`], and the density-differentiated
    /// `F^{(ε_I)}_P[X]` in [`FockPGeometry::total`] — and the only reason they
    /// were Cartesian-only was this signature.
    ///
    /// # Errors
    /// As [`Self::fock_p_directions`], plus anything the seed refuses for the
    /// given direction variant (a strain direction on a molecule with no
    /// cell, a non-finite strain).
    pub fn fock_p_seeded_directions(
        &self,
        dir_a: &Direction,
        dir_b: &Direction,
        x: &Matrix,
    ) -> Result<FockPGeometry> {
        self.refuse_unsupported(false)?;
        let nat = self.molecule.len();
        let potential = &self.generated.scc_potential;
        let nao = potential.overlap.nrows();
        if x.nrows() != nao || x.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: "frozen kernel Jet: density direction X".to_string(),
                expected: format!("{nao}x{nao}"),
                actual: format!("{}x{}", x.nrows(), x.ncols()),
            });
        }
        let scale = x.max_abs().max(f64::MIN_POSITIVE);
        for i in 0..nao {
            for j in 0..nao {
                let asym = (x[(i, j)] - x[(j, i)]).abs();
                if !(asym <= 1.0e-12 * scale) {
                    return Err(GxtbError::InvalidInput(format!(
                        "frozen kernel Jet: the density direction X must be symmetric (the SCC \
                         kernel is defined on symmetric directions); |X_ij − X_ji| = {asym:.3e} \
                         at ({i}, {j}) against max |X| = {scale:.3e}"
                    )));
                }
            }
        }
        if self.density.nrows() != nao || self.density.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: "frozen kernel Jet: density".to_string(),
                expected: format!("{nao}x{nao}"),
                actual: format!("{}x{}", self.density.nrows(), self.density.ncols()),
            });
        }

        // The working Jet `(t_a, t_b, s)`: the two directions carry the
        // TABLE seed to second order (bit for bit the production derivative
        // tables), the third variable moves no nucleus and carries the
        // density direction `P(s) = P + sX`.
        let seed = self.seed()?;
        let zero = vec![[0.0; 3]; nat];
        let dirs = JetDirections::new(
            vec![
                dir_a.clone(),
                dir_b.clone(),
                // The density variable moves no nucleus and no lattice row,
                // so it is a zero CARTESIAN pattern whatever the other two
                // directions are.
                Direction::Cartesian(zero),
            ],
            2,
        )?;
        let geometry = seed.seed::<3, 3, 20>(&dirs)?;
        let s_index = Pair::index_of(&[0, 0, 1]).expect("the density variable of the pair Jet");
        let engine = Engine::<3, 3, 20>::build(
            self,
            geometry,
            &[true, true, false],
            &[(0, self.density), (s_index, x)],
            3,
        )?;
        Ok(pair_read_out(&engine.evaluate()?))
    }

    /// [`Self::fock_p_directions`] on an OPEN-SHELL reference (the open-shell frozen-kernel engine): the
    /// per-spin density directions `(X^α, X^β)` on the density variable, the
    /// spin-free channels on the total density `P^α + P^β`, the unified
    /// exchange as the production per-spin swap
    /// `−X[P_tot] + 2 X[P^σ]` (the λ tuples from the TOTAL shell charges, the
    /// λ-response `−V[P_tot] + 2(V[P^α] + V[P^β])`), and the spin-polarization
    /// channel `±(W m)` on the shell magnetization `m = pop(P^α) − pop(P^β)` —
    /// every channel on the same working Jet, so the `s¹` slots are the
    /// per-spin `F^{(α)}_P[X^α, X^β]` of the coupled UCPHF kernel and the
    /// `s⁰` slots the per-spin frozen Focks. Returns `(α, β)`.
    ///
    /// # Errors
    /// A closed-shell state; the shape and symmetry checks of the closed-shell
    /// entry on both directions; anything the engine refuses (a finite field
    /// on a cell (the periodic electric-field response), solvation, NN shifts, the legacy CN-scaled hardness
    /// probe, the split exchange path); the diagnostic `DIAG_SPIN_SCALE`
    /// lever. An open-shell Γ cell is carried (the periodic open-shell response).
    pub fn fock_p_directions_unrestricted(
        &self,
        dir_a: &[[f64; 3]],
        dir_b: &[[f64; 3]],
        x_alpha: &Matrix,
        x_beta: &Matrix,
    ) -> Result<(FockPGeometry, FockPGeometry)> {
        self.refuse_unsupported(true)?;
        let nat = self.molecule.len();
        for (label, dir) in [("a", dir_a), ("b", dir_b)] {
            if dir.len() != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("frozen kernel Jet: direction {label}"),
                    expected: format!("{nat} atom displacements"),
                    actual: format!("{} atom displacements", dir.len()),
                });
            }
        }
        self.fock_p_seeded_directions_unrestricted(
            &Direction::Cartesian(dir_a.to_vec()),
            &Direction::Cartesian(dir_b.to_vec()),
            x_alpha,
            x_beta,
        )
    }

    /// [`Self::fock_p_directions_unrestricted`] on two seeded directions of
    /// any kind (the open-shell sibling of [`Self::fock_p_seeded_directions`]):
    /// a strain amplitude is carried exactly like a nuclear pattern, on the
    /// same per-spin channels.
    ///
    /// # Errors
    /// As [`Self::fock_p_directions_unrestricted`].
    pub fn fock_p_seeded_directions_unrestricted(
        &self,
        dir_a: &Direction,
        dir_b: &Direction,
        x_alpha: &Matrix,
        x_beta: &Matrix,
    ) -> Result<(FockPGeometry, FockPGeometry)> {
        self.refuse_unsupported(true)?;
        let nat = self.molecule.len();
        let state = &self.generated.electronic_state;
        let (p_alpha, p_beta) = (
            state
                .alpha_density
                .as_ref()
                .expect("checked by refuse_unsupported"),
            state
                .beta_density
                .as_ref()
                .expect("checked by refuse_unsupported"),
        );
        self.check_density_direction("X^α", x_alpha)?;
        self.check_density_direction("X^β", x_beta)?;
        // The engine's density is the TOTAL density: the caller's `density`
        // must be `P^α + P^β`.
        self.check_total_density(p_alpha, p_beta)?;
        let seed = self.seed()?;
        let zero = vec![[0.0; 3]; nat];
        let dirs = JetDirections::new(vec![dir_a.clone(), dir_b.clone(), Direction::Cartesian(zero)], 2)?;
        let geometry = seed.seed::<3, 3, 20>(&dirs)?;
        let s_index = Pair::index_of(&[0, 0, 1]).expect("the density variable of the pair Jet");
        let engine = Engine::<3, 3, 20>::build_with_spin(
            self,
            geometry,
            &[true, true, false],
            &[(0, p_alpha), (s_index, x_alpha)],
            &[(0, p_beta), (s_index, x_beta)],
            3,
        )?;
        let output = engine.evaluate()?;
        let beta = output.total_beta.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "frozen kernel Jet: the open-shell engine returned no β Fock".to_string(),
            )
        })?;
        let alpha_out = pair_read_out_of(&output, &output.total, false);
        let beta_out = pair_read_out_of(&output, beta, true);
        Ok((alpha_out, beta_out))
    }

    /// The Taylor coefficients `F_k` of the SCC Fock `F[P(t); R(t)]` along
    /// one nuclear `pattern` (a displacement per atom, the Jet variable `t`
    /// scaling it) with the polynomial density `P(t) = Σ_k t^k P_k` given by
    /// `densities[k]` (TAYLOR-normalized coefficient matrices; `densities[0]`
    /// is the converged `P`, and the list may stop below `order`, the
    /// missing coefficients being zero) — the Fock coefficients the arbitrary-order response
    /// recursion of `taylor_response` needs for a NUCLEAR direction (the design notes
    /// §4b): the geometry is the Route-A seed of the pattern (exact to
    /// `order`), every channel is evaluated on the working Jet
    /// `Jet<1, 4, 5>` with the expansions capped at `order`, and the operator
    /// terms (`H0`, ACP, the H0 anisotropy) ride in the same Jets. Also the
    /// pure third- and fourth-order FROZEN Fock along the pattern: with the
    /// converged density alone, `k!·F_k` is `∂^k F|_P`.
    ///
    /// # Errors
    /// Anything [`Self::fock_p_directions`] refuses; `order` outside `1..=4`;
    /// more than `order + 1` coefficients, a non-square one, or a first one
    /// that is not this engine's density.
    pub fn fock_taylor_along(
        &self,
        pattern: &[[f64; 3]],
        order: usize,
        densities: &[Matrix],
    ) -> Result<FockTaylor> {
        self.refuse_unsupported(false)?;
        let nat = self.molecule.len();
        if pattern.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "frozen kernel Jet: Taylor pattern".to_string(),
                expected: format!("{nat} atom displacements"),
                actual: format!("{} atom displacements", pattern.len()),
            });
        }
        if !(1..=4).contains(&order) {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: the Taylor order must be in 1..=4, got {order}"
            )));
        }
        let potential = &self.generated.scc_potential;
        let nao = potential.overlap.nrows();
        if densities.is_empty() || densities.len() > order + 1 {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: the Taylor density needs 1..={} coefficient matrices \
                 (P_0 ..= P_order), got {}",
                order + 1,
                densities.len()
            )));
        }
        for (k, m) in densities.iter().enumerate() {
            if m.nrows() != nao || m.ncols() != nao {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("frozen kernel Jet: Taylor density coefficient P_{k}"),
                    expected: format!("{nao}x{nao}"),
                    actual: format!("{}x{}", m.nrows(), m.ncols()),
                });
            }
        }
        let scale = self.density.max_abs().max(f64::MIN_POSITIVE);
        let mut worst = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst = worst.max((densities[0][(i, j)] - self.density[(i, j)]).abs());
            }
        }
        if !(worst <= 1.0e-12 * scale) {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: the Taylor density's P_0 differs from the engine's \
                 converged density by {worst:.3e} (max |P| = {scale:.3e})"
            )));
        }
        let geometry = self.line_geometry(pattern, order)?;
        let entries: Vec<(usize, &Matrix)> = densities
            .iter()
            .enumerate()
            .map(|(k, m)| (Line::index_of(&[k as u8]).expect("k <= 4"), m))
            .collect();
        let engine = Engine::<1, 4, 5>::build(self, geometry, &[true], &entries, order)?;
        let output = engine.evaluate()?;
        let positions: Vec<usize> = (0..=order)
            .map(|k| Line::index_of(&[k as u8]).expect("k <= 4"))
            .collect();
        let fock: Vec<Matrix> = positions
            .iter()
            .map(|&p| output.total.taylor_matrix(p))
            .collect();
        let overlap: Vec<Matrix> = positions
            .iter()
            .map(|&p| {
                output
                    .overlap_taylor
                    .iter()
                    .find(|(position, _)| *position == p)
                    .map(|(_, m)| m.clone())
                    .unwrap_or_else(|| Matrix::zeros(nao, nao))
            })
            .collect();
        let channels = output
            .channels
            .iter()
            .map(|channel| {
                (
                    channel.id,
                    channel.status.clone(),
                    channel
                        .jet
                        .as_ref()
                        .map(|jet| positions.iter().map(|&p| jet.taylor_matrix(p)).collect()),
                )
            })
            .collect();
        Ok(FockTaylor {
            order,
            fock,
            overlap,
            channels,
            provenance: Provenance::Analytic,
        })
    }

    /// The two Fock series along a nuclear pattern at fixed collinear spin.
    pub(super) fn spin_fock_taylor_along(
        &self,
        pattern: &[[f64; 3]],
        order: usize,
        densities: &[[Matrix; 2]],
    ) -> Result<SpinFockTaylor> {
        self.refuse_unsupported(true)?;
        if !(1..=4).contains(&order) || densities.is_empty() || densities.len() > order + 1 {
            return Err(GxtbError::InvalidInput(
                "open-shell nuclear Taylor response requires order 1 through 4 and its density coefficients".into(),
            ));
        }
        let nao = self.generated.overlap.nrows();
        if densities.iter().flatten().any(|m| m.nrows() != nao || m.ncols() != nao) {
            return Err(GxtbError::InvalidInput(
                "open-shell nuclear Taylor density coefficients must have the AO metric shape".into(),
            ));
        }
        let geometry = self.line_geometry(pattern, order)?;
        let entries = |spin| {
            densities
                .iter()
                .enumerate()
                .map(|(degree, pair)| (degree, &pair[spin]))
                .collect::<Vec<_>>()
        };
        let engine = Engine::<1, 4, 5>::build_with_spin(
            self, geometry, &[true], &entries(0), &entries(1), order,
        )?;
        let output = engine.evaluate()?;
        let beta = output.total_beta.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("open-shell nuclear Taylor engine did not return the beta Fock".into())
        })?;
        let fock = (0..=order)
            .map(|k| [output.total.taylor_matrix(k), beta.taylor_matrix(k)])
            .collect();
        let mut overlap = vec![Matrix::zeros(nao, nao); order + 1];
        for (k, metric) in output.overlap_taylor {
            if let Some(value) = overlap.get_mut(k) {
                *value = metric;
            }
        }
        Ok(SpinFockTaylor { fock, overlap })
    }

    /// Density-only Fock coefficients for three Cartesian field variables.
    /// The field couplings are affine and are added by the response solver.
    pub(super) fn fock_taylor_fixed_geometry(
        &self,
        degree: usize,
        densities: &[Matrix],
        positions: std::ops::Range<usize>,
    ) -> Result<Vec<Matrix>> {
        self.refuse_unsupported(false)?;
        let directions = JetDirections::new(vec![Direction::Field([0.0; 3]); 3], degree)?;
        let geometry = self.seed()?.seed_route_a::<3, 4, 35>(&directions)?;
        let entries = densities.iter().enumerate().collect::<Vec<_>>();
        let engine = Engine::<3, 4, 35>::build(self, geometry, &[false; 3], &entries, degree)?;
        let output = engine.evaluate()?;
        Ok(positions
            .map(|index| output.total.taylor_matrix(index))
            .collect())
    }

    /// The two spin Fock coefficients at a fixed geometry in Cartesian fields.
    pub(super) fn spin_fock_taylor_fixed_geometry(
        &self,
        degree: usize,
        densities: &[[Matrix; 2]],
        positions: std::ops::Range<usize>,
    ) -> Result<Vec<[Matrix; 2]>> {
        self.refuse_unsupported(true)?;
        let directions = JetDirections::new(vec![Direction::Field([0.0; 3]); 3], degree)?;
        let geometry = self.seed()?.seed_route_a::<3, 4, 35>(&directions)?;
        let entries = |spin| {
            densities
                .iter()
                .enumerate()
                .map(|(index, pair)| (index, &pair[spin]))
                .collect::<Vec<_>>()
        };
        let engine = Engine::<3, 4, 35>::build_with_spin(
            self, geometry, &[false; 3], &entries(0), &entries(1), degree,
        )?;
        let output = engine.evaluate()?;
        let beta = output.total_beta.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("the fixed-geometry spin Taylor engine did not return the beta Fock".into())
        })?;
        Ok(positions
            .map(|index| [output.total.taylor_matrix(index), beta.taylor_matrix(index)])
            .collect())
    }

    /// The mixed Fock and overlap derivatives along two Cartesian nuclear
    /// directions with the converged and first-order AO densities supplied.
    /// The linear response to the second-order density is left to the caller.
    pub(super) fn fock_taylor_nuclear_pair(
        &self,
        patterns: [&[[f64; 3]]; 2],
        first: [&[Matrix]; 2],
    ) -> Result<(Vec<Matrix>, Matrix)> {
        let state = &self.generated.electronic_state;
        let spin = state.alpha_density.is_some();
        self.refuse_unsupported(spin)?;
        let directions = JetDirections::new(
            patterns.map(|pattern| Direction::Cartesian(pattern.to_vec())).to_vec(),
            2,
        )?;
        let geometry = self.seed()?.seed::<2, 2, 6>(&directions)?;
        type NuclearPair = Jet<2, 2, 6>;
        let index = |alpha| NuclearPair::index_of(&alpha).expect("second-order Cartesian pair");
        let entries = |base, channel: usize| {
            [
                (0, base),
                (index([1, 0]), &first[0][channel]),
                (index([0, 1]), &first[1][channel]),
            ]
        };
        let engine = if let (Some(a), Some(b)) = (&state.alpha_density, &state.beta_density) {
            Engine::<2, 2, 6>::build_with_spin(
                self, geometry, &[true; 2], &entries(a, 0), &entries(b, 1), 2,
            )?
        } else {
            Engine::<2, 2, 6>::build(self, geometry, &[true; 2], &entries(self.density, 0), 2)?
        };
        let output = engine.evaluate()?;
        let coefficient = index([1, 1]);
        let mut fock = vec![output.total.taylor_matrix(coefficient)];
        if let Some(beta) = &output.total_beta {
            fock.push(beta.taylor_matrix(coefficient));
        }
        let overlap = output.overlap_taylor.into_iter()
            .find_map(|(i, matrix)| (i == coefficient).then_some(matrix))
            .unwrap_or_else(|| Matrix::zeros(self.density.nrows(), self.density.ncols()));
        Ok((fock, overlap))
    }

    /// The third-order FROZEN Fock and metric of three nuclear directions
    /// (`F^{(abc)}_frozen = ∂³F/∂t_a∂t_b∂t_c|_P`, `S^{(abc)}`) — the
    /// `fock([R,R,R])` / `overlap([R,R,R])` seam of the FrozenJet surface,
    /// the third-order Fock seam arbitrary-order response's nuclear directions share: the
    /// three-direction engine on the Route-A seed (exact to third order)
    /// with the converged density alone, read at the `(1, 1, 1)` slot. No
    /// density variable is needed, so all three variables move the nuclei.
    ///
    /// # Errors
    /// Anything [`Self::fock_p_directions`] refuses; a direction of the wrong
    /// length.
    pub fn frozen_triple(
        &self,
        dir_a: &[[f64; 3]],
        dir_b: &[[f64; 3]],
        dir_c: &[[f64; 3]],
    ) -> Result<FrozenTriple> {
        self.refuse_unsupported(false)?;
        let nat = self.molecule.len();
        for (label, dir) in [("a", dir_a), ("b", dir_b), ("c", dir_c)] {
            if dir.len() != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("frozen kernel Jet: direction {label}"),
                    expected: format!("{nat} atom displacements"),
                    actual: format!("{} atom displacements", dir.len()),
                });
            }
        }
        let potential = &self.generated.scc_potential;
        let nao = potential.overlap.nrows();
        if self.density.nrows() != nao || self.density.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: "frozen kernel Jet: density".to_string(),
                expected: format!("{nao}x{nao}"),
                actual: format!("{}x{}", self.density.nrows(), self.density.ncols()),
            });
        }
        let seed = self.seed()?;
        let dirs = JetDirections::new(
            vec![
                Direction::Cartesian(dir_a.to_vec()),
                Direction::Cartesian(dir_b.to_vec()),
                Direction::Cartesian(dir_c.to_vec()),
            ],
            3,
        )?;
        let geometry = seed.seed_route_a::<3, 3, 20>(&dirs)?;
        let engine = Engine::<3, 3, 20>::build(
            self,
            geometry,
            &[true, true, true],
            &[(0, self.density)],
            3,
        )?;
        let output = engine.evaluate()?;
        let slot = Pair::index_of(&[1, 1, 1]).expect("(1,1,1) is inside the pair truncation");
        let fock = output.total.derivative_matrix(slot);
        let overlap = output
            .overlap_taylor
            .iter()
            .find(|(position, _)| *position == slot)
            .map(|(_, m)| m.scaled(Pair::FACTORIAL[slot]))
            .unwrap_or_else(|| Matrix::zeros(nao, nao));
        Ok(FrozenTriple {
            fock,
            overlap,
            provenance: Provenance::Analytic,
        })
    }

    /// [`Self::fock_p_directions`] for two Cartesian COORDINATES
    /// `a = 3·atom + axis`, `b` (unit patterns).
    ///
    /// # Errors
    /// A coordinate outside `0..3N`, or anything [`Self::fock_p_directions`]
    /// refuses.
    pub fn fock_p_coordinates(&self, a: usize, b: usize, x: &Matrix) -> Result<FockPGeometry> {
        let nat = self.molecule.len();
        let unit = |coordinate: usize| -> Result<Vec<[f64; 3]>> {
            if coordinate >= 3 * nat {
                return Err(GxtbError::InvalidInput(format!(
                    "frozen kernel Jet: coordinate {coordinate} is outside 0..{}",
                    3 * nat
                )));
            }
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            Ok(pattern)
        };
        self.fock_p_directions(&unit(a)?, &unit(b)?, x)
    }

    /// The density direction `x` has the AO shape and is symmetric.
    fn check_density_direction(&self, label: &str, x: &Matrix) -> Result<()> {
        let nao = self.generated.scc_potential.overlap.nrows();
        if x.nrows() != nao || x.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: format!("frozen kernel Jet: density direction {label}"),
                expected: format!("{nao}x{nao}"),
                actual: format!("{}x{}", x.nrows(), x.ncols()),
            });
        }
        let scale = x.max_abs().max(f64::MIN_POSITIVE);
        for i in 0..nao {
            for j in 0..nao {
                let asym = (x[(i, j)] - x[(j, i)]).abs();
                if !(asym <= 1.0e-12 * scale) {
                    return Err(GxtbError::InvalidInput(format!(
                        "frozen kernel Jet: the density direction {label} must be symmetric; \
                         |X_ij − X_ji| = {asym:.3e} at ({i}, {j}) against max |X| = {scale:.3e}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// The engine's density is `P^α + P^β` of the open-shell state.
    fn check_total_density(&self, p_alpha: &Matrix, p_beta: &Matrix) -> Result<()> {
        let nao = self.density.nrows();
        let scale = self.density.max_abs().max(f64::MIN_POSITIVE);
        let mut worst = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst = worst.max((p_alpha[(i, j)] + p_beta[(i, j)] - self.density[(i, j)]).abs());
            }
        }
        if !(worst <= 1.0e-12 * scale) {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: the engine's density must be the total density P^α + P^β \
                 of the open-shell state (deviation {worst:.3e} on scale {scale:.3e})"
            )));
        }
        Ok(())
    }

    /// The channel Jets at FIRST geometric order along `pattern` (Jet variable
    /// 0) with one density direction per further variable and the
    /// density-independent operators left out. `ORDER = 2` holds the kernel
    /// actions `∂_t F_P[X]`; `ORDER = 3` the second density derivative
    /// `∂_t F_PP[X, X]` as well. Slots of second and higher geometric order
    /// are not filled (the seed is first order).
    fn kernel_along<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        pattern: &[[f64; 3]],
        directions: &[KernelDirection<'_>],
    ) -> Result<EngineOutput<D, ORDER, N>> {
        if directions.is_empty() || directions.len() + 1 != D {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: {} density directions on a {D}-variable Jet",
                directions.len()
            )));
        }
        let spin = matches!(directions[0], KernelDirection::Spin(..));
        self.refuse_unsupported(spin)?;
        let nat = self.molecule.len();
        if pattern.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "frozen kernel Jet: first-order pattern".to_string(),
                expected: format!("{nat} atom displacements"),
                actual: format!("{} atom displacements", pattern.len()),
            });
        }
        let variable = |k: usize| -> usize {
            let mut alpha = [0_u8; D];
            alpha[k] = 1;
            Jet::<D, ORDER, N>::index_of(&alpha).expect("a first-order multi-index")
        };
        let mut moves = [false; D];
        moves[0] = true;
        let mut patterns = vec![Direction::Cartesian(pattern.to_vec())];
        patterns.extend(
            directions
                .iter()
                .map(|_| Direction::Cartesian(vec![[0.0; 3]; nat])),
        );
        let geometry = self
            .seed()?
            .seed::<D, ORDER, N>(&JetDirections::new(patterns, 1)?)?;
        let engine = if spin {
            let state = &self.generated.electronic_state;
            let (p_alpha, p_beta) = (
                state.alpha_density.as_ref().expect("refuse_unsupported"),
                state.beta_density.as_ref().expect("refuse_unsupported"),
            );
            self.check_total_density(p_alpha, p_beta)?;
            let mut alpha = vec![(0, p_alpha)];
            let mut beta = vec![(0, p_beta)];
            for (k, direction) in directions.iter().enumerate() {
                let KernelDirection::Spin(x_alpha, x_beta) = direction else {
                    return Err(GxtbError::InvalidInput(
                        "frozen kernel Jet: every density direction must carry both spins"
                            .to_string(),
                    ));
                };
                self.check_density_direction("X^α", x_alpha)?;
                self.check_density_direction("X^β", x_beta)?;
                alpha.push((variable(k + 1), *x_alpha));
                beta.push((variable(k + 1), *x_beta));
            }
            Engine::<D, ORDER, N>::build_with_spin(self, geometry, &moves, &alpha, &beta, ORDER)?
        } else {
            let mut density = vec![(0, self.density)];
            for (k, direction) in directions.iter().enumerate() {
                let KernelDirection::Closed(x) = direction else {
                    return Err(GxtbError::InvalidInput(
                        "frozen kernel Jet: every density direction must be a closed-shell one"
                            .to_string(),
                    ));
                };
                self.check_density_direction("X", x)?;
                density.push((variable(k + 1), *x));
            }
            Engine::<D, ORDER, N>::build(self, geometry, &moves, &density, ORDER)?
        };
        engine.without_operators().evaluate()
    }

    /// `∂_t F_P[X]` along `pattern`: `[F]` on a closed shell, `[α, β]` for a
    /// per-spin direction. The `[1, 0]` slot of
    /// [`Self::fock_p_seeded_directions`], without its second geometric order
    /// and without the operators.
    pub(crate) fn kernel_first_order(
        &self,
        pattern: &[[f64; 3]],
        x: KernelDirection<'_>,
    ) -> Result<Vec<Matrix>> {
        let output = self.kernel_along::<2, 2, 6>(pattern, &[x])?;
        let slot = Jet::<2, 2, 6>::index_of(&[1, 1]).expect("inside the truncation");
        Ok(output.spin_slots(slot))
    }

    /// [`Self::kernel_first_order`] for two density directions on one
    /// geometry: `(∂_t F_P[X], ∂_t F_P[Y])`.
    pub(crate) fn kernel_first_order_pair(
        &self,
        pattern: &[[f64; 3]],
        x: KernelDirection<'_>,
        y: KernelDirection<'_>,
    ) -> Result<(Vec<Matrix>, Vec<Matrix>)> {
        type Two = Jet<3, 2, 10>;
        let output = self.kernel_along::<3, 2, 10>(pattern, &[x, y])?;
        let slot = |alpha| Two::index_of(&alpha).expect("inside the truncation");
        Ok((
            output.spin_slots(slot([1, 1, 0])),
            output.spin_slots(slot([1, 0, 1])),
        ))
    }

    /// `∂_t F_P[X]` and `∂_t F_PP[X, X]` along `pattern`, the latter also
    /// split off for the λ-response channel `exchange.vsh`.
    pub(crate) fn kernel_and_second_first_order(
        &self,
        pattern: &[[f64; 3]],
        x: KernelDirection<'_>,
    ) -> Result<KernelSecondFirstOrder> {
        type Second = Jet<2, 3, 10>;
        let output = self.kernel_along::<2, 3, 10>(pattern, &[x])?;
        let slot = |alpha| Second::index_of(&alpha).expect("inside the truncation");
        let second = slot([1, 2]);
        let nao = output.total.n;
        let vsh_second = output
            .channels
            .iter()
            .find(|channel| channel.id == "exchange.vsh")
            .and_then(|channel| channel.jet.as_ref())
            .map_or_else(|| Matrix::zeros(nao, nao), |jet| jet.derivative_matrix(second));
        Ok(KernelSecondFirstOrder {
            kernel: output.spin_slots(slot([1, 1])),
            second: output.spin_slots(second),
            vsh_second,
        })
    }
}

/// A density direction of the first-order entries.
#[derive(Clone, Copy)]
pub(crate) enum KernelDirection<'m> {
    /// A closed-shell (total) density direction `X`.
    Closed(&'m Matrix),
    /// The per-spin directions `(X^α, X^β)` of an open-shell reference.
    Spin(&'m Matrix, &'m Matrix),
}

/// [`FrozenKernelJet::kernel_and_second_first_order`]: per-spin lists hold one
/// matrix on a closed shell and `[α, β]` on an open one.
pub(crate) struct KernelSecondFirstOrder {
    /// `∂_t F_P[X]`.
    pub(crate) kernel: Vec<Matrix>,
    /// `∂_t F_PP[X, X]`.
    pub(crate) second: Vec<Matrix>,
    /// The `exchange.vsh` part of `second` (α Fock on an open shell).
    pub(crate) vsh_second: Matrix,
}

impl<const D: usize, const ORDER: usize, const N: usize> EngineOutput<D, ORDER, N> {
    /// One derivative slot of the summed Fock: `[F]`, or `[α, β]`.
    fn spin_slots(&self, slot: usize) -> Vec<Matrix> {
        std::iter::once(&self.total)
            .chain(self.total_beta.as_ref())
            .map(|jet| jet.derivative_matrix(slot))
            .collect()
    }
}

/// The pair object's read-out of the generic engine: the `s¹`, `s²` and `s⁰`
/// slots at the seed multi-indices of [`FockPGeometry::multi_index`].
fn pair_read_out(output: &EngineOutput<3, 3, 20>) -> FockPGeometry {
    pair_read_out_of(output, &output.total, false)
}

/// [`pair_read_out`] of one spin Fock: `total` is the α or β Fock Jet and
/// `beta` selects each channel's β Jet where it differs from the α one.
fn pair_read_out_of(
    output: &EngineOutput<3, 3, 20>,
    total: &JetMat<3, 3, 20>,
    beta: bool,
) -> FockPGeometry {
    let nao = total.n;
    let slot = |alpha: &[u8; 2], s: u8| Pair::index_of(&[alpha[0], alpha[1], s]);
    let read = |jet: Option<&JetMat<3, 3, 20>>, alpha: &[u8; 2], s: u8| -> Matrix {
        match (jet, slot(alpha, s)) {
            (Some(jet), Some(index)) => jet.derivative_matrix(index),
            _ => Matrix::zeros(nao, nao),
        }
    };
    let channels: Vec<ChannelFockP> = output
        .channels
        .iter()
        .map(|channel| {
            let jet = if beta {
                channel.jet_beta.as_ref().or(channel.jet.as_ref())
            } else {
                channel.jet.as_ref()
            };
            ChannelFockP {
                id: channel.id,
                status: channel.status.clone(),
                derivatives: G::MULTI_INDEX
                    .iter()
                    .map(|alpha| read(jet, alpha, 1))
                    .collect(),
                second_density: SECOND_DENSITY_INDEX
                    .iter()
                    .map(|alpha| read(jet, alpha, 2))
                    .collect(),
                frozen: G::MULTI_INDEX
                    .iter()
                    .map(|alpha| read(jet, alpha, 0))
                    .collect(),
            }
        })
        .collect();
    let total_slices: Vec<Matrix> = G::MULTI_INDEX
        .iter()
        .map(|alpha| read(Some(total), alpha, 1))
        .collect();
    let total_second_density: Vec<Matrix> = SECOND_DENSITY_INDEX
        .iter()
        .map(|alpha| read(Some(total), alpha, 2))
        .collect();
    let total_frozen = G::MULTI_INDEX
        .iter()
        .map(|alpha| read(Some(total), alpha, 0))
        .collect();
    let total = total_slices;
    let overlap_ab = Pair::index_of(&[1, 1, 0]).and_then(|slot| {
        output
            .overlap_taylor
            .iter()
            .find(|(position, _)| *position == slot)
            .map(|(_, m)| m.scaled(Pair::FACTORIAL[slot]))
    });
    FockPGeometry {
        multi_index: G::MULTI_INDEX.to_vec(),
        channels,
        total,
        second_density_index: SECOND_DENSITY_INDEX.to_vec(),
        total_second_density,
        total_frozen: Some(total_frozen),
        frozen_refusal: None,
        overlap_ab,
        provenance: Provenance::Analytic,
    }
}

// ---------------------------------------------------------------------------
// The per-call engine state
// ---------------------------------------------------------------------------

/// Everything one evaluation reads, seeded — const-generic over the working
/// Jet `Jet<D, ORDER, N>`: the geometry directions and the density are both
/// Jet-valued in the same variables, so one engine serves the pair object
/// (`(t_a, t_b, s)`, `P(s) = P + sX`) and the single-direction Taylor object
/// (`t`, `P(t) = Σ_k t^k P_k`).
struct Engine<'e, 'a, const D: usize, const ORDER: usize, const N: usize> {
    jet: &'e FrozenKernelJet<'a>,
    potential: &'e GeneratedSccPotential,
    nat: usize,
    nao: usize,
    nshell: usize,
    /// The Jet matrix builder seed and the geometry it was seeded on (the operator
    /// terms of the frozen slot are built from them, the frozen Fock Hessian Jet).
    seed: &'e CartesianOverlapSeed,
    geometry: SeededGeometry<Jet<D, ORDER, N>>,
    /// The highest total degree any expansion is carried to (`≤ ORDER`).
    max_degree: usize,
    /// `S(t)` as a Jet matrix (value slot = the production metric).
    overlap: JetMat<D, ORDER, N>,
    /// `(position, S_α)`: the Taylor coefficient matrices of `S(t)` at the
    /// geometry-only positions the seed is exact at (position 0 = the
    /// production metric) — the exchange expansion's input.
    overlap_taylor: Vec<(usize, Matrix)>,
    /// `P(t)` as a Jet matrix.
    density: JetMat<D, ORDER, N>,
    /// `(position, P_α)`: the Taylor coefficient matrices of the density
    /// (position 0 = the converged density).
    density_taylor: Vec<(usize, Matrix)>,
    /// `r_A(t)` per atom.
    positions: Vec<[Jet<D, ORDER, N>; 3]>,
    /// The q-vSZP contraction coefficients per shell, `c(q_EEQ(t), CN(t))`.
    coefficients: Vec<Vec<Jet<D, ORDER, N>>>,
    /// The global g-xTB erf coordination number `CN_A(t)` (the driver of
    /// `η(CN)`, `μ(CN)`, the repulsion `α(CN)` and the AES `S_mu(CN)`).
    cn: Vec<Jet<D, ORDER, N>>,
    /// Mulliken shell charges `q_s(t) = q_ref − pop_s(P(t); S(t))`.
    q_shell: Vec<Jet<D, ORDER, N>>,
    /// Atomic charges `Q_A(t)`.
    q_atom: Vec<Jet<D, ORDER, N>>,
    /// The base-point shell charges (values), for the production lookups.
    q_shell_value: Vec<f64>,
    /// Open-shell mode: the per-spin density coefficient lists `[α, β]`
    /// (position 0 = the converged spin densities), `None` on a closed shell.
    spin_taylor: Option<[Vec<(usize, Matrix)>; 2]>,
    /// Open-shell mode: `P^α(t)`, `P^β(t)` as Jet matrices.
    spin_density: Option<[JetMat<D, ORDER, N>; 2]>,
    /// The periodic frozen-kernel Jet: the periodic kernel tables of a closed-shell cell (the image
    /// sets, Ewald splitting and per-sector inputs of the density-Jet frozen
    /// functional); `None` for a molecule.
    periodic: Option<&'e FrozenContext<'a>>,
    /// Whether [`Self::evaluate`] builds the density-independent operator
    /// terms (`H0`, ACP, the H0 anisotropy, the reference-charge potentials).
    /// They fill the `s⁰` slots only; an evaluation that reads nothing but
    /// density derivatives skips them ([`Self::without_operators`]).
    operators: bool,
}

impl<'e, 'a, const D: usize, const ORDER: usize, const N: usize> Engine<'e, 'a, D, ORDER, N> {
    /// The engine without the density-independent operator terms: the `s⁰`
    /// slots of its output are then NOT the frozen Fock, every slot with a
    /// density variable is unchanged.
    fn without_operators(mut self) -> Self {
        self.operators = false;
        self
    }

    /// The parameter view the SCF ran under: the NN-xTB shifts of the state
    /// (none on a plain g-xTB state, where this is `gxtb()`), so every value
    /// slot is checked against the production tables at the SAME parameter
    /// point.
    fn view(&self) -> GxtbParameterView<'e> {
        self.potential
            .parameters
            .gxtb_with_shifts(self.jet.generated.electronic_state.nn_shift_view())
    }

    /// Seed the engine: `geometry` (already seeded on the working Jet; the
    /// variables flagged in `geometry_variables` move nuclei, the others are
    /// density-only), the density coefficients `density` (`(position,
    /// matrix)`, position 0 = the converged density), and the degree cap
    /// `max_degree` of every expansion.
    fn build(
        jet: &'e FrozenKernelJet<'a>,
        geometry: SeededGeometry<Jet<D, ORDER, N>>,
        geometry_variables: &[bool],
        density: &[(usize, &Matrix)],
        max_degree: usize,
    ) -> Result<Self> {
        let owned: Vec<(usize, Matrix)> = density.iter().map(|(p, m)| (*p, (*m).clone())).collect();
        Self::build_inner(jet, geometry, geometry_variables, owned, None, max_degree)
    }

    /// [`Self::build`] on an OPEN-SHELL reference: the per-spin coefficient
    /// lists (position 0 = the converged spin densities); the total density
    /// the spin-free channels read is their position-wise sum.
    fn build_with_spin(
        jet: &'e FrozenKernelJet<'a>,
        geometry: SeededGeometry<Jet<D, ORDER, N>>,
        geometry_variables: &[bool],
        alpha: &[(usize, &Matrix)],
        beta: &[(usize, &Matrix)],
        max_degree: usize,
    ) -> Result<Self> {
        let alpha: Vec<(usize, Matrix)> = alpha.iter().map(|(p, m)| (*p, (*m).clone())).collect();
        let beta: Vec<(usize, Matrix)> = beta.iter().map(|(p, m)| (*p, (*m).clone())).collect();
        let mut positions: Vec<usize> = alpha.iter().chain(beta.iter()).map(|(p, _)| *p).collect();
        positions.sort_unstable();
        positions.dedup();
        let mut total: Vec<(usize, Matrix)> = Vec::with_capacity(positions.len());
        for position in positions {
            let mut sum: Option<Matrix> = None;
            for (p, m) in alpha.iter().chain(beta.iter()) {
                if *p != position {
                    continue;
                }
                match sum.as_mut() {
                    Some(acc) => acc.add_assign(m)?,
                    None => sum = Some(m.clone()),
                }
            }
            total.push((position, sum.expect("a listed position")));
        }
        Self::build_inner(
            jet,
            geometry,
            geometry_variables,
            total,
            Some([alpha, beta]),
            max_degree,
        )
    }

    fn build_inner(
        jet: &'e FrozenKernelJet<'a>,
        geometry: SeededGeometry<Jet<D, ORDER, N>>,
        geometry_variables: &[bool],
        density: Vec<(usize, Matrix)>,
        spin: Option<[Vec<(usize, Matrix)>; 2]>,
        max_degree: usize,
    ) -> Result<Self> {
        let potential = &jet.generated.scc_potential;
        let nat = jet.molecule.len();
        let nao = potential.overlap.nrows();
        let nshell = potential.shells.len();
        if geometry_variables.len() != D {
            return Err(GxtbError::DimensionMismatch {
                context: "frozen kernel Jet: geometry variable flags".to_string(),
                expected: format!("{D} flags (one per Jet variable)"),
                actual: format!("{} flags", geometry_variables.len()),
            });
        }
        if max_degree > ORDER {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: the degree cap {max_degree} exceeds the working Jet's \
                 order {ORDER}"
            )));
        }
        if density.first().is_none_or(|(position, _)| *position != 0) {
            return Err(GxtbError::InvalidInput(
                "frozen kernel Jet: the density coefficient list must start with the \
                 converged density at position 0"
                    .to_string(),
            ));
        }
        for (position, m) in &density {
            if *position >= N {
                return Err(GxtbError::InvalidInput(format!(
                    "frozen kernel Jet: density coefficient position {position} is outside \
                     the working Jet ({N} coefficients)"
                )));
            }
            if m.nrows() != nao || m.ncols() != nao {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("frozen kernel Jet: density coefficient at {position}"),
                    expected: format!("{nao}x{nao}"),
                    actual: format!("{}x{}", m.nrows(), m.ncols()),
                });
            }
        }

        // --- the Jet matrix builder seed and the overlap Jet -------------------------
        let seed = jet.seed()?;
        check_shells(seed.shells(), &potential.shells)?;
        let exact_degree = max_degree.min(geometry.driver_order);
        let alphas: Vec<[u8; D]> = Jet::<D, ORDER, N>::MULTI_INDEX
            .iter()
            .copied()
            .filter(|alpha| {
                let degree: usize = alpha.iter().map(|&k| k as usize).sum();
                degree <= exact_degree
                    && alpha
                        .iter()
                        .zip(geometry_variables.iter())
                        .all(|(&k, &moves)| moves || k == 0)
            })
            .collect();
        let builder = seed.builder::<D, ORDER, N>(&geometry, MatrixKind::RawOverlap)?;
        let set = materialize(
            &builder,
            &MaterializeMask::<D>::exactly(alphas.clone())?.allow_full(),
        )?;
        let mut overlap_taylor: Vec<(usize, Matrix)> = Vec::with_capacity(alphas.len());
        for alpha in &alphas {
            let position = Jet::<D, ORDER, N>::index_of(alpha).expect("a listed multi-index");
            let derivative = set.derivative(alpha).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "frozen kernel Jet: the overlap builder returned no {alpha:?} block"
                ))
            })?;
            if position == 0 {
                // The value slot is the PRODUCTION metric (one expression,
                // one metric). The builder's value differs from it by at most
                // the diagonal regularizer, which the off-diagonal check
                // below cannot see, so the check is a shell-consistency check.
                let mut worst = 0.0_f64;
                for i in 0..nao {
                    for j in 0..nao {
                        if i != j {
                            worst =
                                worst.max((derivative[(i, j)] - potential.overlap[(i, j)]).abs());
                        }
                    }
                }
                if !(worst <= 1.0e-12) {
                    return Err(GxtbError::InvalidInput(format!(
                        "frozen kernel Jet: the Jet overlap builder's value slot differs from \
                         the production overlap off the diagonal by {worst:.3e}; the seed's \
                         shells are not the state's shells"
                    )));
                }
                overlap_taylor.push((0, potential.overlap.clone()));
            } else {
                overlap_taylor.push((
                    position,
                    derivative.scaled(1.0 / Jet::<D, ORDER, N>::FACTORIAL[position]),
                ));
            }
        }
        let mut overlap = JetMat::<D, ORDER, N>::zeros(nao);
        for i in 0..nao {
            for j in 0..nao {
                *overlap.at_mut(i, j) =
                    jet_from_entries(overlap_taylor.iter().map(|(p, m)| (*p, m[(i, j)])));
            }
        }

        // --- positions, coefficients ----------------------------------------
        let positions: Vec<[Jet<D, ORDER, N>; 3]> = geometry.positions.clone();
        let coefficients: Vec<Vec<Jet<D, ORDER, N>>> = geometry
            .coefficients
            .iter()
            .map(|shell| shell.raw.clone())
            .collect();

        // --- the g-xTB erf CN as a Jet over the seeded positions ------------
        let periodic = jet.periodic_context()?;
        let cn: Vec<Jet<D, ORDER, N>> = match periodic {
            // The periodic frozen-kernel Jet: the image-summed CN is the seed's own descriptor leg (the
            // table seed composes the periodic production derivative tables,
            // Route A walks the production image set); its value slot must be
            // the production periodic CN.
            Some(_) => {
                let production = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
                    jet.calculator.parameters(),
                    jet.molecule,
                    jet.generated.electronic_state.nn_shift_view(),
                )?;
                if production.values.len() != nat || geometry.cn_h0.len() != nat {
                    return Err(GxtbError::DimensionMismatch {
                        context: "frozen kernel Jet: periodic g-xTB erf CN".to_string(),
                        expected: format!("{nat} atoms"),
                        actual: format!(
                            "{} production / {} seeded values",
                            production.values.len(),
                            geometry.cn_h0.len()
                        ),
                    });
                }
                for (atom, (seeded, &value)) in geometry
                    .cn_h0
                    .iter()
                    .zip(production.values.iter())
                    .enumerate()
                {
                    check_value(
                        &format!("periodic g-xTB erf CN of atom {atom}"),
                        seeded.value(),
                        value,
                    )?;
                }
                geometry.cn_h0.clone()
            }
            None => {
                let view = potential
                    .parameters
                    .gxtb_with_shifts(jet.generated.electronic_state.nn_shift_view());
                let mut rcov = Vec::with_capacity(nat);
                for (atom_index, atom) in jet.molecule.atoms().iter().enumerate() {
                    let z = atom.atomic_number;
                    let radius = view.cn_rcov_for_atom(z, atom_index)?;
                    if !(radius.is_finite() && radius > 0.0) {
                        return Err(GxtbError::InvalidInput(format!(
                            "frozen kernel Jet: the CN covalent radius of Z={z} must be positive \
                             and finite, got {radius}"
                        )));
                    }
                    rcov.push(radius);
                }
                let mut cn = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
                for i in 0..nat {
                    for j in (i + 1)..nat {
                        let r = distance(&positions[i], &positions[j]);
                        if r.value() <= 1.0e-12 || r.value() > GXTB_ERF_CN_CUTOFF {
                            continue;
                        }
                        let contribution = d4_erf_count(r, rcov[i] + rcov[j], GXTB_ERF_CN_KCN, 1.0);
                        cn[i] += contribution;
                        cn[j] += contribution;
                    }
                }
                for (atom, (jet_cn, seeded)) in cn.iter().zip(geometry.cn_h0.iter()).enumerate() {
                    let deviation = (jet_cn.value() - seeded.value()).abs();
                    if !(deviation <= VALUE_CHECK_TOL * seeded.value().abs().max(1.0)) {
                        return Err(GxtbError::InvalidInput(format!(
                            "frozen kernel Jet: the Jet g-xTB erf CN of atom {atom} ({:.17e}) \
                             does not reproduce the seed's production CN ({:.17e})",
                            jet_cn.value(),
                            seeded.value()
                        )));
                    }
                }
                // Radii that follow the geometry move the count as well; the
                // seed carries that leg.
                if jet.options.nn_path().is_some() {
                    geometry.cn_h0.clone()
                } else {
                    cn
                }
            }
        };

        // --- the density Jet and the Mulliken charges over P(t) --------------
        let density_taylor: Vec<(usize, Matrix)> = density;
        let mut density_jet = JetMat::<D, ORDER, N>::zeros(nao);
        for i in 0..nao {
            for j in 0..nao {
                *density_jet.at_mut(i, j) =
                    jet_from_entries(density_taylor.iter().map(|(p, m)| (*p, m[(i, j)])));
            }
        }
        let mut pop = vec![Jet::<D, ORDER, N>::constant(0.0); nao];
        for mu in 0..nao {
            for nu in 0..nao {
                pop[mu] += overlap.at(mu, nu) * density_jet.at(mu, nu);
            }
        }
        let mut q_shell = vec![Jet::<D, ORDER, N>::constant(0.0); nshell];
        for (mu, &shell) in potential.ao_shell.iter().enumerate() {
            q_shell[shell] += pop[mu];
        }
        for (shell, q) in q_shell.iter_mut().enumerate() {
            *q = potential.reference_shell_populations[shell] - *q;
        }
        let mut q_atom = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
        for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
            q_atom[atom] += q_shell[shell];
        }
        let q_shell_value: Vec<f64> = q_shell.iter().map(|q| q.value()).collect();

        // --- open shell: the per-spin Jet densities --------------------------
        let spin_density = match spin.as_ref() {
            Some([alpha, beta]) => {
                let mut pair: Vec<JetMat<D, ORDER, N>> = Vec::with_capacity(2);
                for (label, list) in [("α", alpha), ("β", beta)] {
                    for (position, m) in list {
                        if *position >= N || m.nrows() != nao || m.ncols() != nao {
                            return Err(GxtbError::InvalidInput(format!(
                                "frozen kernel Jet: the {label} density coefficient at position \
                                 {position} is {}x{} (need {nao}x{nao}, position < {N})",
                                m.nrows(),
                                m.ncols()
                            )));
                        }
                    }
                    let mut jet_matrix = JetMat::<D, ORDER, N>::zeros(nao);
                    for i in 0..nao {
                        for j in 0..nao {
                            *jet_matrix.at_mut(i, j) =
                                jet_from_entries(list.iter().map(|(p, m)| (*p, m[(i, j)])));
                        }
                    }
                    pair.push(jet_matrix);
                }
                let beta_matrix = pair.pop().expect("β");
                let alpha_matrix = pair.pop().expect("α");
                Some([alpha_matrix, beta_matrix])
            }
            None => None,
        };

        Ok(Self {
            jet,
            potential,
            nat,
            nao,
            nshell,
            seed,
            geometry,
            max_degree,
            overlap,
            overlap_taylor,
            density: density_jet,
            density_taylor,
            positions,
            coefficients,
            cn,
            q_shell,
            q_atom,
            q_shell_value,
            spin_taylor: spin,
            spin_density,
            periodic,
            operators: true,
        })
    }

    /// The effective-Coulomb shell hardness `η_s(CN_A(t))` of the γ2/τ3
    /// kernels (zero on an inactive shell), value-checked against the
    /// production resolver.
    fn shell_hardness(&self) -> Result<Vec<Jet<D, ORDER, N>>> {
        let view = self.view();
        let mut eta = Vec::with_capacity(self.nshell);
        let hardness_seed = self.geometry.parameters.shell_hardness_scale.as_deref();
        let hubbard_seed = self.geometry.parameters.atom_hubbard_scale.as_deref();
        for (shell_index, shell) in self.potential.shells.iter().enumerate() {
            if !charge_shell_active(shell) {
                eta.push(Jet::<D, ORDER, N>::constant(0.0));
                continue;
            }
            let z = shell.atomic_number;
            let shell_hardness = view.hubbard_parameter_for_atom(z, shell.atom_index)?
                * view.shell_hubbard_for_atom(z, shell.shell0, shell.atom_index)?;
            let hubbard_cn_scale = view.element_f64("pa_tb2_hubbard_cn", z)?;
            let value = gxtb_effective_coulomb_eta(
                shell_hardness,
                hubbard_cn_scale,
                self.cn[shell.atom_index],
            );
            let reference = required_effective_coulomb_eta(
                &view,
                shell,
                self.cn[shell.atom_index].value(),
                false,
            )?;
            check_value(
                "effective-Coulomb shell hardness η",
                value.value(),
                reference,
            )?;
            // `shell_hubbard` (multiplicative on U_s) and `hubbard`
            // (multiplicative on U_A): η is homogeneous of degree one in
            // both, exactly as `strain_frozen::shell_eta_jet` seeds it.
            let value = match hardness_seed {
                Some(scale) => value * scale[shell_index],
                None => value,
            };
            let value = match hubbard_seed {
                Some(scale) => value * scale[shell.atom_index],
                None => value,
            };
            eta.push(value);
        }
        Ok(eta)
    }

    /// The whole object: every channel on the working Jet.
    fn evaluate(&self) -> Result<EngineOutput<D, ORDER, N>> {
        let potential = self.potential;
        let charge_sign = if potential.use_population_sign_for_charge_potential_ao_mapping {
            1.0
        } else {
            -1.0
        };

        // The shell hardness is shared by γ2 and τ3; built once, only if
        // either is active.
        let eta = if potential.gamma2.is_some() || potential.tau3.is_some() {
            Some(self.shell_hardness()?)
        } else {
            None
        };
        // The γ2 table is shared by `charge.second` and the two degree-1
        // frozen channels; built (and value-checked) once. On a cell it is the
        // Ewald-split image sum, the expensive table of the engine.
        let gamma = match (potential.gamma2.as_ref(), eta.as_ref()) {
            (Some(reference), Some(eta)) => Some(self.gamma2(reference, eta)?),
            _ => None,
        };

        // Every channel lands in one of two lists keyed by its registry id;
        // the registry walk at the end emits them in registry order.
        let mut zeros: Vec<(&'static str, ChannelStatus)> = Vec::new();
        let mut push_zero = |id: &'static str, status: ChannelStatus| zeros.push((id, status));
        let mut computed: Vec<(&'static str, JetMat<D, ORDER, N>)> = Vec::new();
        // Open-shell mode: the β Fock of the channels whose two spin Focks
        // differ (keyed like `computed`; every other channel's β Fock is its
        // α Fock).
        let mut computed_beta: Vec<(&'static str, JetMat<D, ORDER, N>)> = Vec::new();

        const OPERATOR_ZERO: &str = "a density-independent operator: the term's Fock does not \
                                     depend on P, so ∂F/∂P = 0 and every geometric derivative \
                                     of it vanishes";
        const NO_FOCK: &str = "an assembly-level energy term with no Fock contribution";

        for term in term_registry() {
            match term.id {
                "increment" | "repulsion.classical" | "dispersion.geometry" => {
                    push_zero(term.id, ChannelStatus::ProvenZero(NO_FOCK));
                }
                // `magnetic_orbital` is `T^mag`, the London-phased kinetic block of
                // a finite-`B` run: a FIXED one-electron operator whose Fock does
                // not depend on `P`, exactly like the three beside it. Registered
                //; until then it was an `EnergyBreakdown` component
                // with no registry row at all.
                "eht_h0" | "eht_h0.anisotropy" | "acp" | "spin_zeeman" | "magnetic_orbital" => {
                    push_zero(term.id, ChannelStatus::ProvenZero(OPERATOR_ZERO));
                }
                "external_field" => push_zero(
                    term.id,
                    ChannelStatus::ProvenZero(
                        "the field couples through the P-independent shell potential −F·R_A \
                         and the P-independent AES dipole operator −F: ∂F/∂P = 0",
                    ),
                ),
                "charge.first_offsite" => push_zero(
                    term.id,
                    ChannelStatus::ProvenZero(
                        "E = −Σ q_i Δρ^ref_j γ2_ji is linear in q(P) with a constant Δρ^ref: \
                         its shell potential is P-independent",
                    ),
                ),
                "charge.second_reference" => push_zero(
                    term.id,
                    ChannelStatus::ProvenZero(
                        "E = Σ q_i q_ref,j γ2_ji is linear in q(P) (q_ref is a constant): its \
                         shell potential is P-independent (the registry's degree-2 label \
                         counts the constant reference charge as a density power)",
                    ),
                ),
                "spin" => match self.spin_channel()? {
                    Some((alpha, beta)) => {
                        computed.push((term.id, alpha));
                        computed_beta.push((term.id, beta));
                    }
                    None if self.spin_taylor.is_some() => {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                    None => push_zero(
                        term.id,
                        ChannelStatus::ProvenZero(
                            "closed-shell reference: the spin channel couples to P^α − P^β, \
                             which a singlet direction leaves identically zero",
                        ),
                    ),
                },
                "solvation.alpb" => {
                    // Re-checked here and not only in `refuse_unsupported`:
                    // the two key on different fields, and running the CPCM
                    // chain on an ALPB model would be incorrect without a message.
                    if let Some(request) =
                        self.jet.options.solvation.as_ref().filter(|request| {
                            crate::solvation::quadratic_jet::supported(Some(request))
                        })
                    {
                        let numbers: Vec<_> = potential
                            .molecule
                            .atoms()
                            .iter()
                            .map(|a| a.atomic_number)
                            .collect();
                        let (_, v) = crate::solvation::quadratic_jet::energy_potential(
                            request,
                            &self.positions,
                            &numbers,
                            &self.q_atom,
                        )?;
                        let shell: Vec<_> = potential.shell_atoms.iter().map(|&a| v[a]).collect();
                        let mut fock = JetMat::zeros(self.nao);
                        let sign = if potential.use_population_sign_for_charge_potential_ao_mapping
                        {
                            1.0
                        } else {
                            -1.0
                        };
                        shell_potential_to_ao(
                            &mut fock,
                            &self.overlap,
                            &potential.ao_shell,
                            &shell,
                            sign,
                        );
                        computed.push((term.id, fock));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "charge.first_onsite" => {
                    if potential.include_first_order_onsite && potential.first_order_mu.is_some() {
                        let sign = if potential
                            .use_population_sign_for_first_order_onsite_potential_ao_mapping
                        {
                            1.0
                        } else {
                            -1.0
                        };
                        computed.push((term.id, self.first_order_onsite(sign)?));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "charge.second" => {
                    if let Some(gamma) = gamma.as_ref() {
                        let sign = if potential
                            .use_population_sign_for_second_order_charge_potential_ao_mapping
                        {
                            1.0
                        } else {
                            -1.0
                        };
                        computed.push((term.id, self.second_order(gamma, sign)));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "charge.third_onsite" => {
                    if potential.include_third_order_onsite
                        && let Some(gamma3) = potential.gamma3_shell.as_ref()
                    {
                        computed.push((term.id, self.third_order_onsite(gamma3, charge_sign)));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "charge.third_twobody" => {
                    if let (Some(gamma3), Some(tau3), Some(eta)) = (
                        potential.gamma3_shell.as_ref(),
                        potential.tau3.as_ref(),
                        eta.as_ref(),
                    ) {
                        computed.push((
                            term.id,
                            self.third_order_twobody(gamma3, tau3, eta, charge_sign)?,
                        ));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "charge.fourth" => {
                    if let Some(gamma4) = potential.gamma4_shell.as_ref() {
                        computed.push((term.id, self.fourth_order(gamma4, charge_sign)));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "aes" => {
                    if potential.aes_enabled && potential.aes_multipole_parameters.is_some() {
                        computed.push((term.id, self.aes(charge_sign)?));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "repulsion.charge" => {
                    if let (Some(elements), Some(matrix), Some(pair)) = (
                        potential.repulsion_elements.as_ref(),
                        potential.repulsion_matrix.as_ref(),
                        potential.repulsion_pair.as_ref(),
                    ) {
                        computed.push((
                            term.id,
                            self.repulsion_charge(elements, matrix, pair, charge_sign)?,
                        ));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "dispersion.d4_scf" => {
                    let active = potential.d4srev().is_some_and(|bundle| {
                        bundle.frequencies.is_some() && bundle.reference_tables.is_some()
                    });
                    if active {
                        computed.push((term.id, self.d4_scf(charge_sign)?));
                    } else {
                        push_zero(term.id, ChannelStatus::Inactive);
                    }
                }
                "exchange.unified" => match self.spin_taylor.as_ref() {
                    None => match self.exchange_over(&self.density_taylor)? {
                        Some((direct, vsh)) => {
                            computed.push((term.id, direct));
                            computed.push(("exchange.vsh", vsh));
                        }
                        None => {
                            push_zero(term.id, ChannelStatus::Inactive);
                            push_zero("exchange.vsh", ChannelStatus::Inactive);
                        }
                    },
                    Some([alpha, beta]) => {
                        // The production open-shell exchange
                        // (`unrestricted_spin_g_focks`): the breakdown at the
                        // total density carries `X[P_tot] + V[P_tot]`, and the
                        // swap adds `−X[P_tot] + 2X[P^σ]` and
                        // `−V[P_tot] + 2(V[P^α] + V[P^β])` — net, with the
                        // spin-free channels above carrying NO exchange,
                        // `F^σ_x = 2X[P^σ]` and the λ-response
                        // `2(V[P^α] + V[P^β])`, the λ tuples from the TOTAL
                        // shell charges throughout (the coupled UCPHF kernel
                        // is built the same way).
                        match (self.exchange_over(alpha)?, self.exchange_over(beta)?) {
                            (Some((direct_alpha, vsh_alpha)), Some((direct_beta, vsh_beta))) => {
                                let mut common_vsh = vsh_alpha;
                                common_vsh.add_assign(&vsh_beta);
                                let alpha_direct = direct_alpha.clone_scaled(2.0);
                                let beta_direct = direct_beta.clone_scaled(2.0);
                                let alpha_vsh = common_vsh.clone_scaled(2.0);
                                let beta_vsh = alpha_vsh.clone_scaled(1.0);
                                computed.push((term.id, alpha_direct));
                                computed_beta.push((term.id, beta_direct));
                                computed.push(("exchange.vsh", alpha_vsh));
                                computed_beta.push(("exchange.vsh", beta_vsh));
                            }
                            _ => {
                                push_zero(term.id, ChannelStatus::Inactive);
                                push_zero("exchange.vsh", ChannelStatus::Inactive);
                            }
                        }
                    }
                },
                "exchange.mfx" | "exchange.bocorr" | "exchange.ofx" => {
                    push_zero(term.id, ChannelStatus::FoldedInto("exchange.unified"));
                }
                // `exchange.vsh` is emitted next to `exchange.unified` above so
                // the two production stages of one exchange evaluation stay
                // adjacent.
                "exchange.vsh" => {}
                "nn_density" => match self.density_head_channel()? {
                    Some((alpha, beta)) => {
                        computed.push((term.id, alpha));
                        computed_beta.extend(beta.map(|beta| (term.id, beta)));
                    }
                    None => push_zero(term.id, ChannelStatus::Inactive),
                },
                other => {
                    return Err(GxtbError::InvalidInput(format!(
                        "frozen kernel Jet: the term registry carries a channel this engine does \
                         not classify: {other:?} (add it here — a new SCC term must not leak \
                         through as a silent zero)"
                    )));
                }
            }
        }
        // Density-independent operators contribute to the frozen Fock but
        // to neither density derivative.
        let mut frozen_overrides = if self.operators {
            self.operator_frozen()?
        } else {
            Vec::new()
        };
        if let Some(gamma) = gamma.as_ref().filter(|_| self.operators) {
            if potential.include_first_order_offsite
                && potential.first_order_delta_reference.is_some()
            {
                frozen_overrides.push((
                    "charge.first_offsite",
                    self.first_offsite(gamma, charge_sign),
                ));
            }
            if potential.include_second_order_reference
                && potential.first_order_delta_reference.is_some()
            {
                let sign =
                    if potential.use_population_sign_for_second_order_charge_potential_ao_mapping {
                        1.0
                    } else {
                        -1.0
                    };
                frozen_overrides.push((
                    "charge.second_reference",
                    self.second_reference(gamma, sign)?,
                ));
            }
        }
        let base = potential.electric_field.unwrap_or([0.0; 3]);
        let moving = self.geometry.field;
        let field: [Jet<D, ORDER, N>; 3] = std::array::from_fn(|axis| {
            moving.map_or(Jet::constant(0.0), |field| field[axis]) + Jet::constant(base[axis])
        });
        if self.operators && field.iter().any(is_live) {
            frozen_overrides.push((
                "external_field",
                self.electric_field_fock(field, charge_sign)?,
            ));
        }
        // Emit in registry order; `exchange.vsh` (the λ-response stage of the
        // same production exchange evaluation) sits right after
        // `exchange.unified`, where the registry lists it.
        let mut all: Vec<EngineChannel<D, ORDER, N>> =
            Vec::with_capacity(zeros.len() + computed.len());
        for term in term_registry() {
            let id = term.id;
            if let Some(index) = computed.iter().position(|(cid, _)| *cid == id) {
                let (cid, matrix) = computed.remove(index);
                let jet_beta = computed_beta
                    .iter()
                    .position(|(bid, _)| *bid == id)
                    .map(|k| computed_beta.remove(k).1);
                all.push(EngineChannel {
                    id: cid,
                    status: ChannelStatus::Computed,
                    jet: Some(matrix),
                    jet_beta,
                });
            } else if let Some(index) = zeros.iter().position(|(zid, _)| *zid == id) {
                let (zid, status) = zeros.remove(index);
                let jet = frozen_overrides
                    .iter()
                    .position(|(oid, _)| *oid == zid)
                    .map(|k| frozen_overrides.remove(k).1);
                all.push(EngineChannel {
                    id: zid,
                    status,
                    jet,
                    jet_beta: None,
                });
            } else {
                return Err(GxtbError::InvalidInput(format!(
                    "frozen kernel Jet: registry channel {id:?} was neither computed nor \
                     classified"
                )));
            }
        }
        if !computed_beta.is_empty() {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: {} β channels found no α channel to attach to",
                computed_beta.len()
            )));
        }
        if !(computed.is_empty() && zeros.is_empty()) {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: {} computed and {} classified channels are not in the term \
                 registry",
                computed.len(),
                zeros.len()
            )));
        }
        if let Some((oid, _)) = frozen_overrides.first() {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: the frozen slice of {oid:?} found no channel to attach to"
            )));
        }

        let mut total = JetMat::<D, ORDER, N>::zeros(self.nao);
        for channel in &all {
            if let Some(jet) = &channel.jet {
                total.add_assign(jet);
            }
        }
        let total_beta = self.spin_taylor.as_ref().map(|_| {
            let mut beta = JetMat::<D, ORDER, N>::zeros(self.nao);
            for channel in &all {
                if let Some(jet) = channel.jet_beta.as_ref().or(channel.jet.as_ref()) {
                    beta.add_assign(jet);
                }
            }
            beta
        });
        Ok(EngineOutput {
            channels: all,
            total,
            total_beta,
            overlap_taylor: self.overlap_taylor.clone(),
        })
    }

    // -----------------------------------------------------------------------
    // Spin polarization (open-shell mode)
    // -----------------------------------------------------------------------

    /// `spin` on an open-shell reference: `E = ½ mᵀ W m` on the shell
    /// magnetization `m_s(t) = pop_s(P^α(t)) − pop_s(P^β(t))` over the Jet
    /// metric, the shell potential `v = W m` mapped with the population sign
    /// (`+v` on α, `−v` on β — `spin_energy_potential_gradient` and
    /// `add_shell_population_potential_to_ao`). `None` when the coupling is
    /// absent or on a closed shell. The base magnetization is value-checked
    /// against the production `shell_magnetization`.
    fn spin_channel(&self) -> Result<Option<(JetMat<D, ORDER, N>, JetMat<D, ORDER, N>)>> {
        let (Some(coupling), Some([alpha, beta]), Some([alpha_taylor, beta_taylor])) = (
            self.potential.spin_coupling.as_ref(),
            self.spin_density.as_ref(),
            self.spin_taylor.as_ref(),
        ) else {
            return Ok(None);
        };
        let spin_scale: f64 = crate::diagnostics::env_parse_or("DIAG_SPIN_SCALE", 1.0);
        if (spin_scale - 1.0).abs() > f64::EPSILON {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: DIAG_SPIN_SCALE={spin_scale} rescales the spin channel; the \
                 open-shell engine is built for the production scale only"
            )));
        }
        let potential = self.potential;
        let nshell = self.nshell;
        let nao = self.nao;
        if coupling.len() != nshell * nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "frozen kernel Jet: spin coupling".to_string(),
                expected: format!("{} entries", nshell * nshell),
                actual: format!("{}", coupling.len()),
            });
        }
        let populations = |density: &JetMat<D, ORDER, N>| -> Vec<Jet<D, ORDER, N>> {
            let mut pop = vec![Jet::<D, ORDER, N>::constant(0.0); nshell];
            for mu in 0..nao {
                let shell = potential.ao_shell[mu];
                for nu in 0..nao {
                    pop[shell] += self.overlap.at(mu, nu) * density.at(mu, nu);
                }
            }
            pop
        };
        let pop_alpha = populations(alpha);
        let pop_beta = populations(beta);
        let magnetization: Vec<Jet<D, ORDER, N>> = pop_alpha
            .iter()
            .zip(pop_beta.iter())
            .map(|(a, b)| *a - *b)
            .collect();
        let base_alpha = &alpha_taylor
            .iter()
            .find(|(p, _)| *p == 0)
            .expect("position 0 is checked at build")
            .1;
        let base_beta = &beta_taylor
            .iter()
            .find(|(p, _)| *p == 0)
            .expect("position 0 is checked at build")
            .1;
        let reference = potential.shell_magnetization(base_alpha, base_beta)?;
        for (shell, (jet, value)) in magnetization.iter().zip(reference.iter()).enumerate() {
            check_value(
                &format!("shell magnetization of shell {shell}"),
                jet.value(),
                *value,
            )?;
        }
        let scale_seed = self.geometry.parameters.atom_spin_scale.as_deref();
        let scale_derivative = if scale_seed.is_some() {
            crate::response::strain_frozen::spin_scale_derivative(
                self.jet.calculator,
                self.jet.molecule,
                self.jet.options,
            )?
        } else {
            Vec::new()
        };
        if scale_seed.is_some_and(|seed| seed.len() != scale_derivative.len()) {
            return Err(GxtbError::InvalidInput(
                "inconsistent spin-scale path seeds".into(),
            ));
        }
        let v: Vec<Jet<D, ORDER, N>> = (0..nshell)
            .map(|l| {
                let mut acc = Jet::<D, ORDER, N>::constant(0.0);
                for lp in 0..nshell {
                    let atom = potential.shell_atoms[l];
                    let factor = match scale_seed {
                        Some(seed) if atom == potential.shell_atoms[lp] => {
                            Jet::<D, ORDER, N>::constant(1.0) + seed[atom] * scale_derivative[atom]
                        }
                        _ => Jet::<D, ORDER, N>::constant(1.0),
                    };
                    acc += magnetization[lp] * coupling[l * nshell + lp] * factor;
                }
                acc
            })
            .collect();
        let neg: Vec<Jet<D, ORDER, N>> = v.iter().map(|x| -*x).collect();
        let mut alpha_fock = JetMat::<D, ORDER, N>::zeros(nao);
        shell_potential_to_ao(&mut alpha_fock, &self.overlap, &potential.ao_shell, &v, 1.0);
        let mut beta_fock = JetMat::<D, ORDER, N>::zeros(nao);
        shell_potential_to_ao(
            &mut beta_fock,
            &self.overlap,
            &potential.ao_shell,
            &neg,
            1.0,
        );
        Ok(Some((alpha_fock, beta_fock)))
    }

    /// `nn_density`: the potentials `∂E/∂q_A` and `∂E/∂m_A` of an NN model's
    /// density head on the Jet populations and features. The charge potential
    /// maps as every charge channel, the spin one with the population sign
    /// (`+w` on α, `−w` on β), as `GeneratedSccPotential` does. The β Fock is
    /// `None` on a closed shell, whose moments and spin potential vanish.
    #[allow(clippy::type_complexity)]
    fn density_head_channel(
        &self,
    ) -> Result<Option<(JetMat<D, ORDER, N>, Option<JetMat<D, ORDER, N>>)>> {
        let potential = self.potential;
        let Some(head) = potential.density_head.as_ref() else {
            return Ok(None);
        };
        let mut moments = vec![Jet::<D, ORDER, N>::constant(0.0); self.nat];
        if let Some([alpha, beta]) = self.spin_density.as_ref() {
            for mu in 0..self.nao {
                let atom = potential.shell_atoms[potential.ao_shell[mu]];
                for nu in 0..self.nao {
                    moments[atom] += self.overlap.at(mu, nu) * (alpha.at(mu, nu) - beta.at(mu, nu));
                }
            }
        }
        let (charge, spin) = head.potentials_jet(
            &self.q_atom,
            &moments,
            self.geometry.parameters.density_moves.as_ref(),
        )?;
        let shells = |atoms: &[Jet<D, ORDER, N>]| -> Vec<Jet<D, ORDER, N>> {
            potential
                .shell_atoms
                .iter()
                .map(|&atom| atoms[atom])
                .collect()
        };
        let sign = if potential.use_population_sign_for_charge_potential_ao_mapping {
            1.0
        } else {
            -1.0
        };
        let mut common = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(
            &mut common,
            &self.overlap,
            &potential.ao_shell,
            &shells(&charge),
            sign,
        );
        if self.spin_density.is_none() {
            return Ok(Some((common, None)));
        }
        let spin = shells(&spin);
        let mut beta = common.clone_scaled(1.0);
        shell_potential_to_ao(&mut common, &self.overlap, &potential.ao_shell, &spin, 1.0);
        shell_potential_to_ao(&mut beta, &self.overlap, &potential.ao_shell, &spin, -1.0);
        Ok(Some((common, Some(beta))))
    }

    // -----------------------------------------------------------------------
    // Charge channels
    // -----------------------------------------------------------------------

    /// `charge.first_onsite`: `v_t = μ_t(CN) S(Q_A) [+ Σ_{s∈A} μ_s q_s S'(Q_A)]`.
    fn first_order_onsite(&self, sign: f64) -> Result<JetMat<D, ORDER, N>> {
        let potential = self.potential;
        let view = self.view();
        let (kdis, kx, ks) = first_order_switch_values(
            potential.first_order_kdis,
            potential.first_order_kx,
            potential.first_order_ks,
        )?;
        let mu_reference = potential
            .first_order_mu
            .as_ref()
            .expect("checked by the caller");
        let legacy = self.jet.options.include_first_order_ipea_legacy_cn_scaling;
        let mut mu = Vec::with_capacity(self.nshell);
        for (shell_index, shell) in potential.shells.iter().enumerate() {
            let base = view.shell_ipea_raw(shell.atomic_number, shell.shell0)?;
            let slope = view.element_f64("pa_tb1_ipea_cn", shell.atomic_number)?;
            let cn = self.cn[shell.atom_index];
            let shift = if legacy {
                (cn + 1.0).sqrt() - 1.0
            } else {
                (cn + FIRST_ORDER_CN_EPS).sqrt() - FIRST_ORDER_CN_OFFSET
            };
            let value = (shift * slope + 1.0) * base;
            check_value(
                "first-order IPEA μ(CN)",
                value.value(),
                mu_reference[shell_index],
            )?;
            mu.push(value);
        }
        let switch: Vec<Jet<D, ORDER, N>> = self
            .q_atom
            .iter()
            .map(|&q| first_order_switch(q, kdis, kx, ks))
            .collect();
        let mut v: Vec<Jet<D, ORDER, N>> = (0..self.nshell)
            .map(|shell| mu[shell] * switch[potential.shell_atoms[shell]])
            .collect();
        if potential.include_first_order_onsite_switch_derivative {
            let dswitch: Vec<Jet<D, ORDER, N>> = self
                .q_atom
                .iter()
                .map(|&q| switch_prime(q, kdis, kx, ks))
                .collect();
            let mut adjoint = vec![Jet::<D, ORDER, N>::constant(0.0); self.nat];
            for shell in 0..self.nshell {
                let atom = potential.shell_atoms[shell];
                adjoint[atom] += mu[shell] * self.q_shell[shell] * dswitch[atom];
            }
            for shell in 0..self.nshell {
                v[shell] += adjoint[potential.shell_atoms[shell]];
            }
        }
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &potential.ao_shell, &v, sign);
        Ok(fock)
    }

    /// `charge.first_offsite` (the frozen Fock Hessian Jet, frozen slot only): the s-independent
    /// shell potential `v_i = −Σ_{j ∉ atom(i)} Δρ^ref_j γ2_ji(t)`
    /// (`first_order_offsite_energy_potential_gradient_with_atoms`).
    fn first_offsite(&self, gamma: &[Vec<Jet<D, ORDER, N>>], sign: f64) -> JetMat<D, ORDER, N> {
        let potential = self.potential;
        let delta = potential
            .first_order_delta_reference
            .as_ref()
            .expect("checked by the caller");
        let mut v = vec![Jet::<D, ORDER, N>::constant(0.0); self.nshell];
        for i in 0..self.nshell {
            for j in 0..self.nshell {
                if potential.shell_atoms[i] == potential.shell_atoms[j] {
                    continue;
                }
                v[i] -= gamma[j][i] * delta[j];
            }
        }
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &potential.ao_shell, &v, sign);
        fock
    }

    /// `charge.second_reference` (the frozen Fock Hessian Jet, frozen slot only): the s-independent
    /// shell potential `v_i = +Σ_{j ∉ atom(i)} q_ref,j γ2_ji(t)`
    /// (`reference_offsite_energy_potential_gradient_with_atoms`), mapped
    /// with the second-order sign as the production stage does.
    fn second_reference(
        &self,
        gamma: &[Vec<Jet<D, ORDER, N>>],
        sign: f64,
    ) -> Result<JetMat<D, ORDER, N>> {
        if let Some(scale) = crate::diagnostics::env_value("DIAG_SECOND_REFERENCE_SCALE") {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: DIAG_SECOND_REFERENCE_SCALE={scale} rescales the reference \
                 offsite potential; the frozen slot is built for the production scale only"
            )));
        }
        let potential = self.potential;
        let reference_charge = potential
            .first_order_delta_reference
            .as_ref()
            .expect("checked by the caller");
        let mut v = vec![Jet::<D, ORDER, N>::constant(0.0); self.nshell];
        for i in 0..self.nshell {
            for j in 0..self.nshell {
                if potential.shell_atoms[i] == potential.shell_atoms[j] {
                    continue;
                }
                v[i] += gamma[j][i] * reference_charge[j];
            }
        }
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &potential.ao_shell, &v, sign);
        Ok(fock)
    }

    /// The P-independent OPERATOR terms as whole Jets (the frozen Fock Hessian Jet): `H0(t)` and
    /// the ACP Hamiltonian `B(t)ᵀ diag(w) B(t)` from the Jet matrix builder, and
    /// `H_aniso(t)` from the frozen functional's block assembly — each
    /// truncated to the degree the seed's descriptor legs are exact at.
    fn operator_frozen(&self) -> Result<Vec<(&'static str, JetMat<D, ORDER, N>)>> {
        let mut out: Vec<(&'static str, JetMat<D, ORDER, N>)> = Vec::new();
        let nao = self.nao;
        let exact_degree = self.max_degree.min(self.geometry.driver_order);
        let alphas: Vec<[u8; D]> = self
            .overlap_taylor
            .iter()
            .map(|(p, _)| Jet::<D, ORDER, N>::MULTI_INDEX[*p])
            .collect();
        let missing = |alpha: &[u8; D]| {
            GxtbError::InvalidInput(format!(
                "frozen kernel Jet: the builder returned no {alpha:?} block"
            ))
        };
        let from_jets = |rows: &[Vec<Jet<D, ORDER, N>>]| -> JetMat<D, ORDER, N> {
            let mut jet = JetMat::<D, ORDER, N>::zeros(nao);
            for (mu, row) in rows.iter().enumerate() {
                for (nu, value) in row.iter().enumerate() {
                    *jet.at_mut(mu, nu) = *value;
                }
            }
            jet.truncate_degree(exact_degree);
            jet
        };
        // --- H0 ---------------------------------------------------------------
        {
            let builder = self
                .seed
                .builder::<D, ORDER, N>(&self.geometry, MatrixKind::H0)?;
            let set = materialize(
                &builder,
                &MaterializeMask::<D>::exactly(alphas.clone())?.allow_full(),
            )?;
            let mut entries: Vec<(usize, Matrix)> = Vec::with_capacity(alphas.len());
            for alpha in &alphas {
                let position = Jet::<D, ORDER, N>::index_of(alpha).expect("a listed multi-index");
                let block = set.derivative(alpha).ok_or_else(|| missing(alpha))?;
                entries.push((
                    position,
                    block.scaled(1.0 / Jet::<D, ORDER, N>::FACTORIAL[position]),
                ));
            }
            let mut jet = JetMat::<D, ORDER, N>::zeros(nao);
            for i in 0..nao {
                for j in 0..nao {
                    *jet.at_mut(i, j) =
                        jet_from_entries(entries.iter().map(|(p, m)| (*p, m[(i, j)])));
                }
            }
            out.push(("eht_h0", jet));
        }
        // --- ACP: F = Σ_p w_p B_pμ B_pν ------------------------------------------
        let state = &self.jet.generated.electronic_state;
        if state.acp_projector_overlap.is_some() {
            if state.acp_hamiltonian_adjoint.is_some()
                || crate::diagnostics::env_value("DIAG_ACP_SCALE").is_some()
            {
                return Err(GxtbError::InvalidInput(
                    "frozen kernel Jet: the frozen ACP slot is built for the production ACP \
                     Hamiltonian only (no upstream adjoint, no DIAG_ACP_SCALE)"
                        .to_string(),
                ));
            }
            let builder = self
                .seed
                .builder::<D, ORDER, N>(&self.geometry, MatrixKind::AcpProjectorOverlap)?;
            let projectors = builder.projectors().clone();
            let shells = self.seed.shells();
            let mut b = vec![vec![Jet::<D, ORDER, N>::constant(0.0); nao]; projectors.rows()];
            // Every (projector, shell) block is independent: built in
            // parallel, placed in order (the values are those of the serial
            // walk entry for entry).
            let block_pairs: Vec<(usize, usize)> = (0..projectors.specs.len())
                .flat_map(|p| (0..shells.len()).map(move |s_index| (p, s_index)))
                .collect();
            let blocks = {
                use rayon::prelude::*;
                block_pairs
                    .par_iter()
                    .map(|&(p, s_index)| builder.per_pair_block(p, s_index))
                    .collect::<Result<Vec<_>>>()?
            };
            for (&(p, s_index), block) in block_pairs.iter().zip(blocks.iter()) {
                let (projector, shell) = (&projectors.specs[p], &shells[s_index]);
                for (i, row) in block.iter().enumerate() {
                    for (j, jet) in row.iter().enumerate() {
                        b[projector.row_offset + i][shell.ao_offset + j] = *jet;
                    }
                }
            }
            let weights = state.acp_projector_weights.as_deref();
            let mut fock = vec![vec![Jet::<D, ORDER, N>::constant(0.0); nao]; nao];
            for (p, row) in b.iter().enumerate() {
                let weight = weights.map_or(1.0, |w| w[p]);
                for mu in 0..nao {
                    let left = row[mu] * weight;
                    for nu in 0..nao {
                        fock[mu][nu] += left * row[nu];
                    }
                }
            }
            out.push(("acp", from_jets(&fock)));
        }
        // --- H0 anisotropy ----------------------------------------------------------
        {
            let view = self.view();
            let positions: Vec<[f64; 3]> = self
                .jet
                .molecule
                .atoms()
                .iter()
                .map(|atom| atom.position)
                .collect();
            if let Some(inputs) = gather_aniso_inputs(
                self.jet.molecule,
                self.jet.options,
                state,
                &view,
                // The periodic frozen-kernel Jet: the periodic field and pair image sets on a cell.
                self.jet.molecule.cell(),
                &positions,
                self.seed.shells(),
            )? {
                let matrix = aniso_matrix_jet(self.seed, &inputs, &self.geometry, nao)?;
                out.push(("eht_h0.anisotropy", from_jets(&matrix)));
            }
        }
        Ok(out)
    }

    /// The molecular one-electron field operator used by the SCF. Both the
    /// shell charge map and the atomic dipole integrals depend on geometry.
    fn electric_field_fock(
        &self,
        field: [Jet<D, ORDER, N>; 3],
        charge_sign: f64,
    ) -> Result<JetMat<D, ORDER, N>> {
        let potential = self.potential;
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        let shell_values: Vec<_> = potential
            .shell_atoms
            .iter()
            .map(|&atom| {
                let [x, y, z] = self.positions[atom];
                -(x * field[0] + y * field[1] + z * field[2])
            })
            .collect();
        shell_potential_to_ao(
            &mut fock,
            &self.overlap,
            &potential.ao_shell,
            &shell_values,
            charge_sign,
        );
        if potential.aes_enabled && potential.aes_multipole_parameters.is_some() {
            let shells = &potential.shells;
            let dipole_scales: Vec<f64> = if crate::diagnostics::flag("DIAG_AES_FOCK_DIPSCALE") {
                let view = potential
                    .aes_parameters()
                    .ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "the field dipole map requires AES parameters".into(),
                        )
                    })?
                    .gxtb_with_shifts(self.jet.generated.electronic_state.nn_shift_view());
                self.jet
                    .molecule
                    .atoms()
                    .iter()
                    .enumerate()
                    .map(|(i, atom)| view.aes_dip_scale_for_atom(atom.atomic_number, i))
                    .collect::<Result<_>>()?
            } else {
                vec![1.0; self.nat]
            };
            for (axis, strength) in field
                .into_iter()
                .enumerate()
                .filter(|(_, value)| is_live(value))
            {
                let power = AES_MOMENT_POWERS[axis];
                let builder = |gauge| {
                    self.seed
                        .builder::<D, ORDER, N>(&self.geometry, MatrixKind::Moment { power, gauge })
                };
                let left_builder = builder(MomentGauge::AesPairLeft)?;
                let right_builder = builder(MomentGauge::AesPairRight)?;
                for (i, left) in shells.iter().enumerate() {
                    for (j, right) in shells.iter().enumerate().skip(i) {
                        let mut left_block = left_builder.per_pair_block(i, j)?;
                        let left_strength = strength * dipole_scales[left.atom_index];
                        if left.atom_index == right.atom_index {
                            for entry in left_block.iter_mut().flatten() {
                                *entry *= left_strength;
                            }
                        } else {
                            let right_block = right_builder.per_pair_block(i, j)?;
                            let right_strength = strength * dipole_scales[right.atom_index];
                            for (l, r) in left_block
                                .iter_mut()
                                .flatten()
                                .zip(right_block.iter().flatten())
                            {
                                *l = (*l * left_strength + *r * right_strength) * 0.5;
                            }
                        }
                        for (row, entries) in left_block.into_iter().enumerate() {
                            for (column, value) in entries.into_iter().enumerate() {
                                let mu = left.ao_offset + row;
                                let nu = right.ao_offset + column;
                                *fock.at_mut(mu, nu) += value;
                                if i != j {
                                    *fock.at_mut(nu, mu) += value;
                                }
                            }
                        }
                    }
                }
            }
        }
        fock.truncate_degree(self.max_degree.min(self.geometry.driver_order));
        Ok(fock)
    }

    /// The Jet-valued second-order Coulomb kernel `γ2_ij(r_ij(t), η_i(t), η_j(t))`
    /// (`build_charge_gamma2`, molecular branch; on a cell the periodic
    /// `build_charge_gamma2_periodic` over the seed — the Ewald long range
    /// lifted to the seeded lattice plus the short-range image difference —
    /// through the frozen functional's `gamma2_jet`), value-checked against
    /// the production table.
    fn gamma2(
        &self,
        reference: &Matrix,
        eta: &[Jet<D, ORDER, N>],
    ) -> Result<Vec<Vec<Jet<D, ORDER, N>>>> {
        let potential = self.potential;
        let gamma = match self.periodic {
            Some(context) => {
                let inputs = context.charge.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "frozen kernel Jet: the periodic context carries no charge-family inputs \
                         while the state has a γ2 table"
                            .to_string(),
                    )
                })?;
                gamma2_jet(
                    inputs,
                    self.seed.shells(),
                    &self.geometry,
                    eta,
                    ReciprocalPhase::General,
                )?
            }
            None => {
                let view = self.view();
                let cn_values: Vec<f64> = self.cn.iter().map(|c| c.value()).collect();
                let (_, _, gexp) = charge_second_order_hardness_inputs(
                    &view,
                    &potential.shells,
                    &cn_values,
                    self.jet.options.include_second_order_hubbard_cn_scaling,
                )?;
                let inverse = -1.0 / gexp;
                // `gxtb_effective_coulomb_gamma` at the CONSTANT distance 0 of
                // a same-atom shell pair: `0.0.powf(gexp) + (avg/1)^{−gexp}`
                // is exactly `(avg)^{−gexp}` in `f64` (`exp(−ω·0) = 1`,
                // `0 + x = x`), and a Jet `powf` of an exact zero would be a
                // NaN table, so the branch is taken on the value and written
                // out.
                let at_zero =
                    |eta_i: Jet<D, ORDER, N>, eta_j: Jet<D, ORDER, N>| -> Jet<D, ORDER, N> {
                        let average = harmonic_hubbard_average(eta_i, eta_j);
                        average.powf(-gexp).powf(inverse)
                    };
                let mut gamma =
                    vec![vec![Jet::<D, ORDER, N>::constant(0.0); self.nshell]; self.nshell];
                for i in 0..self.nshell {
                    if !charge_shell_active(&potential.shells[i]) {
                        continue;
                    }
                    gamma[i][i] = at_zero(eta[i], eta[i]);
                    for j in (i + 1)..self.nshell {
                        if !charge_shell_active(&potential.shells[j]) {
                            continue;
                        }
                        let value =
                            if potential.shells[i].atom_index == potential.shells[j].atom_index {
                                at_zero(eta[i], eta[j])
                            } else {
                                let r = distance(
                                    &self.positions[potential.shells[i].atom_index],
                                    &self.positions[potential.shells[j].atom_index],
                                );
                                gxtb_effective_coulomb_gamma(r, eta[i], eta[j], gexp)
                            };
                        gamma[i][j] = value;
                        gamma[j][i] = value;
                    }
                }
                gamma
            }
        };
        for i in 0..self.nshell {
            for j in 0..self.nshell {
                check_value(
                    "second-order γ2 kernel",
                    gamma[i][j].value(),
                    reference[(i, j)],
                )?;
            }
        }
        Ok(gamma)
    }

    /// `charge.second`: `v = γ2(t) q(t, s)` with the production masks.
    fn second_order(&self, gamma: &[Vec<Jet<D, ORDER, N>>], sign: f64) -> JetMat<D, ORDER, N> {
        let potential = self.potential;
        let exclude_same_atom = potential.exclude_second_order_same_atom_pairs;
        let exclude_diagonal = potential.exclude_second_order_diagonal_pairs;
        let mut v = vec![Jet::<D, ORDER, N>::constant(0.0); self.nshell];
        for i in 0..self.nshell {
            for j in 0..self.nshell {
                if exclude_diagonal && i == j {
                    continue;
                }
                if exclude_same_atom && potential.shell_atoms[i] == potential.shell_atoms[j] {
                    continue;
                }
                v[i] += gamma[i][j] * self.q_shell[j];
            }
        }
        let s2: f64 = crate::diagnostics::env_parse_or("DIAG_2ND_SCALE", 1.0);
        if (s2 - 1.0).abs() > 1.0e-12 {
            for value in v.iter_mut() {
                *value *= s2;
            }
        }
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &potential.ao_shell, &v, sign);
        fock
    }

    /// `charge.third_onsite`: `v_s = γ3_s q_s²`.
    fn third_order_onsite(&self, gamma3: &[f64], sign: f64) -> JetMat<D, ORDER, N> {
        let shift = self.geometry.parameters.shell_gamma3_shift.as_deref();
        let v: Vec<Jet<D, ORDER, N>> = (0..self.nshell)
            .map(|s| {
                let q = self.q_shell[s];
                match shift {
                    Some(delta) => q * q * (delta[s] + gamma3[s]),
                    None => q * q * gamma3[s],
                }
            })
            .collect();
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &self.potential.ao_shell, &v, sign);
        fock
    }

    /// The Jet-valued two-body third-order kernel `τ3_ij(r_ij(t), η(t))`
    /// (`build_charge_tau3`, molecular branch), value-checked.
    fn tau3(
        &self,
        reference: &Matrix,
        eta: &[Jet<D, ORDER, N>],
    ) -> Result<Vec<Vec<Jet<D, ORDER, N>>>> {
        let potential = self.potential;
        if let Some(context) = self.periodic {
            // The periodic frozen-kernel Jet: the periodic branch of `build_charge_tau3` over the seed
            // (the onsite term plus the short-range image sum, the home
            // self-pair skipped) through the frozen functional's `tau3_jet`.
            let inputs = context.charge.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "frozen kernel Jet: the periodic context carries no charge-family inputs \
                     while the state has a τ3 table"
                        .to_string(),
                )
            })?;
            let tau = tau3_jet(inputs, self.seed.shells(), &self.geometry, eta)?;
            for i in 0..self.nshell {
                for j in 0..self.nshell {
                    check_value(
                        "periodic third-order τ3 kernel",
                        tau[i][j].value(),
                        reference[(i, j)],
                    )?;
                }
            }
            return Ok(tau);
        }
        let mut tau = vec![vec![Jet::<D, ORDER, N>::constant(0.0); self.nshell]; self.nshell];
        for i in 0..self.nshell {
            if !charge_shell_active(&potential.shells[i]) {
                continue;
            }
            for j in i..self.nshell {
                if !charge_shell_active(&potential.shells[j]) {
                    continue;
                }
                let sum = eta[i] + eta[j];
                if sum.value() <= 1.0e-12 {
                    continue;
                }
                let h = eta[i] * eta[j] * 2.0 / sum;
                let value = if potential.shells[i].atom_index == potential.shells[j].atom_index {
                    h * h * (-TAU3_ONSITE_COEFF)
                } else {
                    let r = distance(
                        &self.positions[potential.shells[i].atom_index],
                        &self.positions[potential.shells[j].atom_index],
                    );
                    if r.value() <= 1.0e-12 {
                        continue;
                    }
                    let u = r / h;
                    let x = u * TAU3_OFFSITE_DECAY;
                    let exp_term = (-x).exp();
                    u * exp_term * (1.0 - x * 0.5) * TAU3_OFFSITE_PREF
                };
                tau[i][j] = value;
                if i != j {
                    tau[j][i] = value;
                }
            }
        }
        for i in 0..self.nshell {
            for j in 0..self.nshell {
                check_value(
                    "third-order τ3 kernel",
                    tau[i][j].value(),
                    reference[(i, j)],
                )?;
            }
        }
        Ok(tau)
    }

    /// `charge.third_twobody`: `v_i = ⅔ γ3_i q_i (τq)_i + ⅓ [τ (γ3 ∘ q²)]_i`.
    fn third_order_twobody(
        &self,
        gamma3: &[f64],
        reference: &Matrix,
        eta: &[Jet<D, ORDER, N>],
        sign: f64,
    ) -> Result<JetMat<D, ORDER, N>> {
        let tau = self.tau3(reference, eta)?;
        let n = self.nshell;
        let shift = self.geometry.parameters.shell_gamma3_shift.as_deref();
        let gamma3_at = |i: usize| -> Jet<D, ORDER, N> {
            match shift {
                Some(delta) => delta[i] + gamma3[i],
                None => Jet::<D, ORDER, N>::constant(gamma3[i]),
            }
        };
        let mut u = vec![Jet::<D, ORDER, N>::constant(0.0); n];
        let mut w = vec![Jet::<D, ORDER, N>::constant(0.0); n];
        for i in 0..n {
            w[i] = match shift {
                Some(_) => self.q_shell[i] * self.q_shell[i] * gamma3_at(i),
                None => self.q_shell[i] * self.q_shell[i] * gamma3[i],
            };
            let mut acc = Jet::<D, ORDER, N>::constant(0.0);
            for j in 0..n {
                acc += tau[i][j] * self.q_shell[j];
            }
            u[i] = acc;
        }
        let mut v = vec![Jet::<D, ORDER, N>::constant(0.0); n];
        for i in 0..n {
            let mut symv = Jet::<D, ORDER, N>::constant(0.0);
            for j in 0..n {
                symv += tau[i][j] * w[j];
            }
            v[i] = match shift {
                Some(_) => self.q_shell[i] * u[i] * (gamma3_at(i) * (2.0 / 3.0)) + symv / 3.0,
                None => self.q_shell[i] * u[i] * ((2.0 / 3.0) * gamma3[i]) + symv / 3.0,
            };
        }
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &self.potential.ao_shell, &v, sign);
        Ok(fock)
    }

    /// `charge.fourth`: `v_s = γ4_s q_s³ / 6`.
    fn fourth_order(&self, gamma4: &[f64], sign: f64) -> JetMat<D, ORDER, N> {
        let v: Vec<Jet<D, ORDER, N>> = (0..self.nshell)
            .map(|s| v_fourth(self.q_shell[s], gamma4[s]))
            .collect();
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &self.potential.ao_shell, &v, sign);
        fock
    }

    // -----------------------------------------------------------------------
    // Repulsion charge channel
    // -----------------------------------------------------------------------

    /// `repulsion.charge`: `v_A = dZ_A/dq · Σ_B M_AB(t) Z_B(q(t, s))`, with the
    /// pair kernel over the Jet distance and `α(CN(t))`.
    fn repulsion_charge(
        &self,
        elements: &[crate::formula::RepulsionElement],
        reference: &Matrix,
        pair: &crate::formula::RepulsionPair,
        sign: f64,
    ) -> Result<JetMat<D, ORDER, N>> {
        let nat = self.nat;
        // `repulsion_alpha` / `repulsion_zeff`: multiplicative on α₀ and Z₀,
        // which α(CN) and Z(q) are homogeneous of degree one in (as
        // `strain_frozen::repulsion_energy_jet` seeds them).
        let alpha_seed = self
            .geometry
            .parameters
            .atom_repulsion_alpha_scale
            .as_deref();
        let zeff_seed = self
            .geometry
            .parameters
            .atom_repulsion_zeff_scale
            .as_deref();
        let alpha: Vec<Jet<D, ORDER, N>> = (0..nat)
            .map(|atom| {
                let value = repulsion_scaled_alpha(elements[atom], self.cn[atom]).alpha;
                match alpha_seed {
                    Some(scale) => value * scale[atom],
                    None => value,
                }
            })
            .collect();
        let matrix = match self.periodic {
            // The periodic frozen-kernel Jet: `repulsion_matrix_images` over the seed (the production
            // image set and cutoff, the home self-pair skipped).
            Some(context) => {
                let inputs = context.repulsion.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "frozen kernel Jet: the periodic context carries no repulsion inputs \
                         while the state has a repulsion matrix"
                            .to_string(),
                    )
                })?;
                repulsion_matrix_jet(inputs, &self.geometry, &alpha)?
            }
            None => {
                let mut matrix = vec![vec![Jet::<D, ORDER, N>::constant(0.0); nat]; nat];
                for i in 0..nat {
                    for j in (i + 1)..nat {
                        let r = distance(&self.positions[i], &self.positions[j]);
                        if r.value() <= 1.0e-14 || r.value() > REPULSION_MATRIX_CUTOFF {
                            continue;
                        }
                        let aij = alpha_pair(alpha[i], alpha[j]);
                        let kernel = pair_kernel_value(r, aij, elements[i], elements[j], pair);
                        matrix[i][j] = kernel;
                        matrix[j][i] = kernel;
                    }
                }
                matrix
            }
        };
        for i in 0..nat {
            for j in 0..nat {
                check_value(
                    "repulsion kernel matrix",
                    matrix[i][j].value(),
                    reference[(i, j)],
                )?;
            }
        }
        let mut zeff = Vec::with_capacity(nat);
        let mut dzeff = Vec::with_capacity(nat);
        for atom in 0..nat {
            let scaled = repulsion_scaled_zeff(elements[atom], self.q_atom[atom]);
            match zeff_seed {
                Some(scale) => {
                    zeff.push(scaled.zeff * scale[atom]);
                    dzeff.push(scaled.dzeff_dq * scale[atom]);
                }
                None => {
                    zeff.push(scaled.zeff);
                    dzeff.push(scaled.dzeff_dq);
                }
            }
        }
        let mut v_atom = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
        for a in 0..nat {
            let mut adjoint = Jet::<D, ORDER, N>::constant(0.0);
            for b in 0..nat {
                adjoint += matrix[a][b] * zeff[b];
            }
            v_atom[a] = dzeff[a] * adjoint;
        }
        let v: Vec<Jet<D, ORDER, N>> = (0..self.nshell)
            .map(|shell| v_atom[self.potential.shell_atoms[shell]])
            .collect();
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &self.potential.ao_shell, &v, sign);
        Ok(fock)
    }

    // -----------------------------------------------------------------------
    // D4 SCF charge channel
    // -----------------------------------------------------------------------

    /// `dispersion.d4_scf`: `v_A = Σ_{B≠A} Σ_refs dispmat_AB(r(t)) c6 (∂W_A/∂q_A) W_B`
    /// over the plain-erf D4 CN as a Jet and the charges `q(t, s)`.
    fn d4_scf(&self, sign: f64) -> Result<JetMat<D, ORDER, N>> {
        let potential = self.potential;
        let bundle = potential.d4srev().expect("checked by the caller");
        let frequencies = bundle.frequencies.as_ref().expect("checked by the caller");
        let reference_tables = bundle
            .reference_tables
            .as_ref()
            .expect("checked by the caller");
        let params = bundle.parameters;
        let nat = self.nat;
        let numbers = self.jet.molecule.atomic_numbers();
        let tables: Vec<&D4ElementReferenceTable> = numbers
            .iter()
            .map(|&z| {
                reference_tables
                    .iter()
                    .find(|table| table.atomic_number == z)
                    .ok_or_else(|| {
                        GxtbError::MissingParameter(format!("D4 reference table for Z={z}"))
                    })
            })
            .collect::<Result<_>>()?;

        // The plain-erf D4 SCF coordination number as a Jet
        // (`d4_erf_coordination_numbers(.., 7.5, 40.0)`): the molecular pair
        // loop, or on a cell `periodic_coordination_sum`'s image walk through
        // the frozen functional's `d4_coordination_jet` (the periodic frozen-kernel Jet).
        let periodic_d4 = match self.periodic {
            Some(context) => Some(context.d4.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "frozen kernel Jet: the periodic context carries no D4 inputs while the \
                     state has an active D4 SCF term"
                        .to_string(),
                )
            })?),
            None => None,
        };
        let cn: Vec<Jet<D, ORDER, N>> = match periodic_d4 {
            Some(inputs) => d4_coordination_jet(inputs, &self.geometry)?,
            None => {
                let view = self.view();
                let denominator_exponent = view.d4_erf_denominator_exponent()?;
                let use_en_factor = crate::diagnostics::flag("DIAG_D4_USE_EN_CN");
                let en_shift = view.d4_erf_en_shift()?;
                let en_denominator = view.d4_erf_en_denominator()?;
                let en_scale = view.d4_erf_en_scale()?;
                let mut cn = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
                for i in 0..nat {
                    for j in (i + 1)..nat {
                        let rcov_i = view.d4_erf_cov_radius(numbers[i])?;
                        let rcov_j = view.d4_erf_cov_radius(numbers[j])?;
                        for (z, rcov) in [(numbers[i], rcov_i), (numbers[j], rcov_j)] {
                            if !(rcov.is_finite() && rcov > 0.0) {
                                return Err(GxtbError::InvalidInput(format!(
                                    "frozen kernel Jet: the D4 erf covalent radius of Z={z} must be \
                                     positive and finite, got {rcov}"
                                )));
                            }
                        }
                        let rcov_sum = rcov_i + rcov_j;
                        let en_factor = if use_en_factor {
                            d4_erf_en_factor(
                                view.d4_erf_pauling_en(numbers[i])?,
                                view.d4_erf_pauling_en(numbers[j])?,
                                en_shift,
                                en_denominator,
                                en_scale,
                            )
                        } else {
                            1.0
                        };
                        let r = distance(&self.positions[i], &self.positions[j]);
                        if r.value() <= 1.0e-12 || r.value() > D4_SCF_CN_CUTOFF {
                            continue;
                        }
                        let contribution =
                            d4_erf_count(r, rcov_sum, D4_SCF_CN_STEEPNESS, denominator_exponent)
                                * en_factor;
                        cn[i] += contribution;
                        cn[j] += contribution;
                    }
                }
                cn
            }
        };
        if let Some(cache) = bundle.scf_coordination_cache.as_ref() {
            for (atom, (jet_cn, &value)) in cn.iter().zip(cache.iter()).enumerate() {
                check_value(
                    &format!("D4 SCF coordination number of atom {atom}"),
                    jet_cn.value(),
                    value,
                )?;
            }
        }

        let v_atom = match periodic_d4 {
            Some(inputs) => self.d4_scf_potential_periodic(inputs, &cn)?,
            None => {
                let mut v_atom = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
                for iat in 0..nat {
                    // `W_i(cn_i, q_i)` and `∂W_i/∂q_i` — the latter through the
                    // argument-derivative trick on the same generic value kernel.
                    for jat in 0..nat {
                        if iat == jat {
                            continue;
                        }
                        let r = distance(&self.positions[iat], &self.positions[jat]);
                        if r.value() <= 1.0e-14 {
                            continue;
                        }
                        let r4r2_i = tables[iat].states.first().map(|s| s.r4r2).unwrap_or(0.0);
                        let r4r2_j = tables[jat].states.first().map(|s| s.r4r2).unwrap_or(0.0);
                        let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
                        let inv_reff = d4_screened_inverse_radius(r, rdamp, params);
                        let dispmat_scale = -(inv_reff.powi(6) * params.base.s6
                            + inv_reff.powi(8) * params.base.s8);
                        let weights_i = d4srev_pairwise_reference_weight_values(
                            cn[iat],
                            self.q_atom[iat],
                            tables[iat],
                            numbers[jat],
                            true,
                        );
                        // `∂W_i/∂q_i = g_i(CN) ζ_i'(q)`: the CN Gaussian weights (the
                        // value kernel without its charge scaling) times the derivative
                        // of the tanh charge scaling, the latter from its closed-form
                        // derivative table composed with the Jet-valued charge
                        // (`taylor_fock::d4_weight_derivative_tables` gates this
                        // factorization against the Jet engine).
                        let dweights_i: Vec<Jet<D, ORDER, N>> =
                            d4srev_pairwise_reference_weight_values(
                                cn[iat],
                                self.q_atom[iat],
                                tables[iat],
                                numbers[jat],
                                false,
                            )
                            .into_iter()
                            .zip(tables[iat].states.iter())
                            .map(|(gaussian, state)| gaussian * zeta_prime(self.q_atom[iat], state))
                            .collect();
                        let weights_j = d4srev_pairwise_reference_weight_values(
                            cn[jat],
                            self.q_atom[jat],
                            tables[jat],
                            numbers[iat],
                            true,
                        );
                        for (iref, state_i) in tables[iat].states.iter().enumerate() {
                            for (jref, state_j) in tables[jat].states.iter().enumerate() {
                                let wi = weights_i[iref];
                                let wj = weights_j[jref];
                                if wi.value().abs() * wj.value().abs() < D4_GWCUT {
                                    continue;
                                }
                                let ref_c6 = d4_dynamic_polarizability_integral::<f64>(
                                    frequencies,
                                    &state_i.polarizability,
                                    &state_j.polarizability,
                                )?;
                                let dispmat = dispmat_scale * ref_c6;
                                v_atom[iat] += dispmat * dweights_i[iref] * wj;
                            }
                        }
                    }
                }
                v_atom
            }
        };
        let v: Vec<Jet<D, ORDER, N>> = (0..self.nshell)
            .map(|shell| v_atom[potential.shell_atoms[shell]])
            .collect();
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        shell_potential_to_ao(&mut fock, &self.overlap, &potential.ao_shell, &v, sign);
        Ok(fock)
    }

    /// The periodic frozen-kernel Jet: the periodic D4 SCF shell-potential source
    /// `v_A = Σ_B Σ_T' dispmat(|r_AB + T|) Σ_refs c6 (∂W_A/∂q_A) W_B`
    /// (`d4srev_pairwise_scf_energy_potential_images`, charge potential; the
    /// home self-pair skipped, the self-images of `A` kept) over the seed and
    /// the frozen functional's gathered D4 inputs (image set, cutoff,
    /// reference tables and `c6` integrals).
    fn d4_scf_potential_periodic(
        &self,
        inputs: &crate::response::strain_frozen::D4Inputs,
        cn: &[Jet<D, ORDER, N>],
    ) -> Result<Vec<Jet<D, ORDER, N>>> {
        let nat = self.nat;
        let params = inputs.params;
        let translations: Vec<[Jet<D, ORDER, N>; 3]> = inputs
            .scf_images
            .iter()
            .map(|image| self.geometry.translation(image.n))
            .collect::<Result<_>>()?;
        let mut v_atom = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
        for iat in 0..nat {
            for jat in 0..nat {
                let (table_i, table_j) = (&inputs.scf_tables[iat], &inputs.scf_tables[jat]);
                let r4r2_i = table_i.states.first().map(|s| s.r4r2).unwrap_or(0.0);
                let r4r2_j = table_j.states.first().map(|s| s.r4r2).unwrap_or(0.0);
                let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
                let weights_i = d4srev_pairwise_reference_weight_values(
                    cn[iat],
                    self.q_atom[iat],
                    table_i,
                    inputs.atomic_numbers[jat],
                    true,
                );
                let dweights_i: Vec<Jet<D, ORDER, N>> = d4srev_pairwise_reference_weight_values(
                    cn[iat],
                    self.q_atom[iat],
                    table_i,
                    inputs.atomic_numbers[jat],
                    false,
                )
                .into_iter()
                .zip(table_i.states.iter())
                .map(|(gaussian, state)| gaussian * zeta_prime(self.q_atom[iat], state))
                .collect();
                let weights_j = d4srev_pairwise_reference_weight_values(
                    cn[jat],
                    self.q_atom[jat],
                    table_j,
                    inputs.atomic_numbers[iat],
                    true,
                );
                // The r-independent reference reduction, hoisted out of the
                // image walk as production does.
                let mut c6_vq = Jet::<D, ORDER, N>::constant(0.0);
                let mut any = false;
                for (iref, wi) in weights_i.iter().enumerate() {
                    for (jref, wj) in weights_j.iter().enumerate() {
                        if wi.value().abs() * wj.value().abs() < D4_GWCUT {
                            continue;
                        }
                        any = true;
                        c6_vq += dweights_i[iref] * *wj * inputs.scf_ref_c6[iat][jat][iref][jref];
                    }
                }
                if !any {
                    continue;
                }
                let rij = [
                    self.positions[iat][0] - self.positions[jat][0],
                    self.positions[iat][1] - self.positions[jat][1],
                    self.positions[iat][2] - self.positions[jat][2],
                ];
                for (image, t) in inputs.scf_images.iter().zip(translations.iter()) {
                    if iat == jat && image.is_home() {
                        continue;
                    }
                    let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                    let r = (shifted[0] * shifted[0]
                        + shifted[1] * shifted[1]
                        + shifted[2] * shifted[2])
                        .sqrt();
                    if r.value() <= 1.0e-14 || r.value() > inputs.scf_cutoff {
                        continue;
                    }
                    let inv_reff = d4_screened_inverse_radius(r, rdamp, params);
                    let dispmat_scale =
                        -(inv_reff.powi(6) * params.base.s6 + inv_reff.powi(8) * params.base.s8);
                    v_atom[iat] += dispmat_scale * c6_vq;
                }
            }
        }
        Ok(v_atom)
    }

    // -----------------------------------------------------------------------
    // AES
    // -----------------------------------------------------------------------

    /// `aes`: the charge channel through the shell map and the dipole /
    /// quadrupole channels through the Jet-valued moment blocks, with the
    /// multipoles `m(t, s)` linear in `s` and the potential `T(R(t)) m`
    /// expanded over the Taylor coefficients of `m`.
    fn aes(&self, charge_sign: f64) -> Result<JetMat<D, ORDER, N>> {
        let potential = self.potential;
        let aes_parameters = potential
            .aes_multipole_parameters
            .as_ref()
            .expect("checked by the caller");
        let view = potential
            .aes_parameters()
            .expect("checked by the caller")
            .gxtb_with_shifts(self.jet.generated.electronic_state.nn_shift_view());
        let nat = self.nat;
        let shells = &potential.shells;

        // --- the moment blocks with their per-pair gauge origins -----------
        // `blocks[(l, r)] = (left_gauge, right_gauge)`; each gauge is the 9
        // spherical blocks of `AES_MOMENT_POWERS` about the named shell's
        // centre (`aes_moment_blocks_at_origin`), the centre itself a Jet.
        let exponents: Vec<Vec<Jet<D, ORDER, N>>> = shells
            .iter()
            .map(|shell| constant_exponents(&shell.exponents))
            .collect();
        let functions: Vec<ShellFunctions<'_, Jet<D, ORDER, N>>> = shells
            .iter()
            .enumerate()
            .map(|(index, shell)| ShellFunctions {
                angular_momentum: shell.angular_momentum,
                center: self.positions[shell.atom_index],
                exponents: &exponents[index],
                coefficients: &self.coefficients[index],
            })
            .collect();
        let blocks_at = |left: usize,
                         right: usize,
                         origin: [Jet<D, ORDER, N>; 3]|
         -> Result<Vec<Vec<Vec<Jet<D, ORDER, N>>>>> {
            // The nine powers from the shell-pair kernel (design §12 PERF);
            // each Cartesian block is bit-identical to its per-function
            // single-power build.
            let carts = moment_blocks_shells(
                &functions[left],
                &functions[right],
                origin,
                &AES_MOMENT_POWERS,
            )?;
            let mut out = Vec::with_capacity(AES_MOMENT_POWERS.len());
            for cart in &carts {
                out.push(spherical_block(
                    cart,
                    shells[left].angular_momentum,
                    shells[right].angular_momentum,
                )?);
            }
            Ok(out)
        };
        // (A nested item cannot use the outer const parameters, so the pair
        // blocks are a generic local type instantiated at the working Jet.)
        struct PairBlocks<J> {
            left_gauge: Vec<Vec<Vec<J>>>,
            right_gauge: Option<Vec<Vec<Vec<J>>>>,
        }
        let mut pair_blocks: Vec<((usize, usize), PairBlocks<Jet<D, ORDER, N>>)> = Vec::new();
        match self.periodic {
            // The periodic frozen-kernel Jet: the production periodic moment cache
            // (`build_aes_moment_block_cache_periodic`) — the per-pair gauged
            // image fold of the periodic Jet seed builder (`MomentGauge::AesPairLeft`
            // / `AesPairRight`; a same-atom pair is the half-sum of the two
            // gauge folds, stored once, exactly as production stores it).
            Some(_) => {
                use rayon::prelude::*;
                // One AES moment builder carries the fold (its power is not
                // read by the multi-power walk); every pair folds all nine
                // powers under both gauges in ONE image walk, the pairs in
                // parallel (independent blocks, placed in pair order).
                let builder: JetElementBuilder<D, ORDER, N> = self.seed.builder::<D, ORDER, N>(
                    &self.geometry,
                    MatrixKind::Moment {
                        power: AES_MOMENT_POWERS[0],
                        gauge: MomentGauge::AesPairLeft,
                    },
                )?;
                let pairs: Vec<(usize, usize)> = (0..shells.len())
                    .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
                    .collect();
                let folded = pairs
                    .par_iter()
                    .map(|&(left, right)| {
                        builder.aes_moment_pair_blocks(left, right, &AES_MOMENT_POWERS)
                    })
                    .collect::<Result<Vec<_>>>()?;
                for ((left, right), (left_gauge, right_gauge)) in pairs.into_iter().zip(folded) {
                    let right_gauge = if shells[left].atom_index == shells[right].atom_index {
                        None
                    } else {
                        Some(right_gauge)
                    };
                    pair_blocks.push((
                        (left, right),
                        PairBlocks {
                            left_gauge,
                            right_gauge,
                        },
                    ));
                }
            }
            None => {
                for left in 0..shells.len() {
                    for right in left..shells.len() {
                        let left_gauge =
                            blocks_at(left, right, self.positions[shells[left].atom_index])?;
                        let right_gauge = if shells[left].atom_index == shells[right].atom_index {
                            None
                        } else {
                            Some(blocks_at(
                                left,
                                right,
                                self.positions[shells[right].atom_index],
                            )?)
                        };
                        pair_blocks.push((
                            (left, right),
                            PairBlocks {
                                left_gauge,
                                right_gauge,
                            },
                        ));
                    }
                }
            }
        }

        // --- the multipoles m(t) (`build_aes_atomic_multipoles`) -----------
        let contract = |left: &ShellBasis,
                        right: &ShellBasis,
                        same_shell: bool,
                        block: &[Vec<Jet<D, ORDER, N>>]|
         -> Jet<D, ORDER, N> {
            let mut value = Jet::<D, ORDER, N>::constant(0.0);
            for row in 0..left.ao_count {
                let ao_row = left.ao_offset + row;
                for col in 0..right.ao_count {
                    let ao_col = right.ao_offset + col;
                    let density = if same_shell {
                        self.density.at(ao_row, ao_col)
                    } else {
                        self.density.at(ao_row, ao_col) + self.density.at(ao_col, ao_row)
                    };
                    value += block[row][col] * density;
                }
            }
            value
        };
        let mut dipoles = vec![[Jet::<D, ORDER, N>::constant(0.0); 3]; nat];
        let mut second_moments = vec![[[Jet::<D, ORDER, N>::constant(0.0); 3]; 3]; nat];
        let mut accumulate_moments = |left: &ShellBasis,
                                      right: &ShellBasis,
                                      same_shell: bool,
                                      target: usize,
                                      blocks: &[Vec<Vec<Jet<D, ORDER, N>>>],
                                      weight: f64| {
            let signed = -weight;
            for axis in 0..3 {
                dipoles[target][axis] += contract(left, right, same_shell, &blocks[axis]) * signed;
            }
            for (k, (row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                let value = contract(left, right, same_shell, &blocks[3 + k]) * signed;
                second_moments[target][*row][*col] += value;
                if row != col {
                    second_moments[target][*col][*row] += value;
                }
            }
        };
        for ((left, right), blocks) in &pair_blocks {
            let (l, r) = (&shells[*left], &shells[*right]);
            if l.atom_index == r.atom_index {
                accumulate_moments(l, r, left == right, l.atom_index, &blocks.left_gauge, 1.0);
            } else {
                accumulate_moments(l, r, false, l.atom_index, &blocks.left_gauge, 0.5);
                let right_gauge = blocks
                    .right_gauge
                    .as_ref()
                    .expect("offsite pair has a right gauge");
                accumulate_moments(l, r, false, r.atom_index, right_gauge, 0.5);
            }
        }
        let mut quadrupoles = vec![[[Jet::<D, ORDER, N>::constant(0.0); 3]; 3]; nat];
        for atom in 0..nat {
            let trace = second_moments[atom][0][0]
                + second_moments[atom][1][1]
                + second_moments[atom][2][2];
            for row in 0..3 {
                for col in 0..3 {
                    let mut value = second_moments[atom][row][col] * 1.5;
                    if row == col {
                        value -= trace * 0.5;
                    }
                    quadrupoles[atom][row][col] = value;
                }
            }
            let dip_scale = if crate::diagnostics::flag("DIAG_AES_MOMENT_DIPSCALE") {
                aes_parameters.dipole_scales[atom]
            } else {
                1.0
            };
            for axis in 0..3 {
                dipoles[atom][axis] *= dip_scale;
            }
        }

        // --- the dipole-kernel scale chain S_mu(CN(t)) ------------------------
        let scales: Vec<Jet<D, ORDER, N>> = if crate::diagnostics::flag("DIAG_AES_NO_SMU") {
            vec![Jet::<D, ORDER, N>::constant(1.0); nat]
        } else {
            let seed = self.geometry.parameters.atom_aes_dipole_scale.as_deref();
            (0..nat)
                .map(|atom| {
                    let chain = (self.cn[atom] + AES_SMU_CN_EPS).sqrt() - AES_SMU_CN_OFFSET;
                    match seed {
                        // `aes_dipole_scale`: ADDITIVE on the table entry s_A,
                        // S_mu = 1 + s_A·chain is affine in it.
                        Some(delta) => {
                            chain * (delta[atom] + aes_parameters.dipole_scales[atom]) + 1.0
                        }
                        None => chain * aes_parameters.dipole_scales[atom] + 1.0,
                    }
                })
                .collect()
        };
        for (atom, (seeded, &stored)) in scales
            .iter()
            .zip(aes_parameters.dipole_kernel_scale.iter())
            .enumerate()
        {
            check_value(
                &format!("AES S_mu(CN) of atom {atom}"),
                seeded.value(),
                stored,
            )?;
        }

        // --- the potential T(R(t)) m(t, s), expanded over the Taylor
        // coefficients of m (the pair interaction is LINEAR in the multipoles)
        let mut charge_potential = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
        let mut dipole_potential = vec![[Jet::<D, ORDER, N>::constant(0.0); 3]; nat];
        let mut quadrupole_potential = vec![[[Jet::<D, ORDER, N>::constant(0.0); 3]; 3]; nat];
        let coefficient_set = |position: usize| -> Option<AesAtomicMultipoles> {
            let charges: Vec<f64> = self
                .q_atom
                .iter()
                .map(|q| q.taylor_coefficients()[position])
                .collect();
            let dip: Vec<[f64; 3]> = dipoles
                .iter()
                .map(|d| [0, 1, 2].map(|k| d[k].taylor_coefficients()[position]))
                .collect();
            let quad: Vec<[[f64; 3]; 3]> = quadrupoles
                .iter()
                .map(|q| {
                    [0, 1, 2].map(|r| [0, 1, 2].map(|c| q[r][c].taylor_coefficients()[position]))
                })
                .collect();
            let nonzero = charges.iter().any(|v| *v != 0.0)
                || dip.iter().flatten().any(|v| *v != 0.0)
                || quad.iter().flatten().flatten().any(|v| *v != 0.0);
            nonzero.then(|| AesAtomicMultipoles {
                charges,
                dipoles: dip,
                quadrupoles: quad,
                damping: aes_parameters.damping,
                radii: aes_parameters.radii.clone(),
                pair_radii: Some(aes_parameters.pair_radii.clone()),
                dipole_kernel_scale: Some(aes_parameters.dipole_kernel_scale.clone()),
            })
        };
        // The periodic frozen-kernel Jet: on a cell the potentials of every coefficient set are
        // evaluated up front, in parallel (each is an independent periodic
        // Jet evaluation; the accumulation below keeps the position order).
        // The energy and Fock flavours differ only under the
        // `DIAG_AES_FOCK_2ND_ONLY` diagnostic, so without it one evaluation
        // serves both — exactly the two production calls' values.
        type PotentialPair<J> = (
            crate::formula::multipole::AesAtomicMultipolePotentialT<J>,
            crate::formula::multipole::AesAtomicMultipolePotentialT<J>,
        );
        let mut periodic_potentials: Vec<Option<PotentialPair<Jet<D, ORDER, N>>>> = Vec::new();
        if let (Some(_), Some(rows), Some(cell)) = (
            self.periodic,
            self.geometry.lattice.as_ref(),
            self.geometry.cell.as_ref(),
        ) {
            use rayon::prelude::*;
            let sets: Vec<Option<AesAtomicMultipoles>> = (0..N)
                .map(|position| {
                    if degree_at::<D, ORDER, N>(position) > self.max_degree {
                        None
                    } else {
                        coefficient_set(position)
                    }
                })
                .collect();
            let separate_flavours = crate::diagnostics::flag("DIAG_AES_FOCK_2ND_ONLY");
            let positions = &self.positions;
            let scales_ref = &scales;
            periodic_potentials = sets
                .par_iter()
                .map(|set| -> Result<Option<PotentialPair<Jet<D, ORDER, N>>>> {
                    let Some(multipoles) = set else {
                        return Ok(None);
                    };
                    let energy = aes_atomic_multipole_energy_potential_periodic_jet(
                        positions,
                        rows,
                        cell,
                        multipoles,
                        scales_ref,
                        false,
                        ReciprocalPhase::General,
                    )?;
                    let fock = if separate_flavours {
                        aes_atomic_multipole_energy_potential_periodic_jet(
                            positions,
                            rows,
                            cell,
                            multipoles,
                            scales_ref,
                            true,
                            ReciprocalPhase::General,
                        )?
                    } else {
                        energy.clone()
                    };
                    Ok(Some((energy, fock)))
                })
                .collect::<Result<Vec<_>>>()?;
        }
        for position in 0..N {
            // Every coefficient of the multipoles up to the degree cap: the
            // density-linear slots are the kernel object, the density-free
            // slots the FROZEN AES potential (the frozen Fock Hessian Jet), and a polynomial density
            // fills the higher density slots too. A coefficient set that is
            // identically zero (the `s²` slots of the pair object, the
            // potential being linear in the multipoles) is skipped.
            if degree_at::<D, ORDER, N>(position) > self.max_degree {
                continue;
            }
            let charges: Vec<f64> = self
                .q_atom
                .iter()
                .map(|q| q.taylor_coefficients()[position])
                .collect();
            let dip: Vec<[f64; 3]> = dipoles
                .iter()
                .map(|d| [0, 1, 2].map(|k| d[k].taylor_coefficients()[position]))
                .collect();
            let quad: Vec<[[f64; 3]; 3]> = quadrupoles
                .iter()
                .map(|q| {
                    [0, 1, 2].map(|r| [0, 1, 2].map(|c| q[r][c].taylor_coefficients()[position]))
                })
                .collect();
            let nonzero = charges.iter().any(|v| *v != 0.0)
                || dip.iter().flatten().any(|v| *v != 0.0)
                || quad.iter().flatten().flatten().any(|v| *v != 0.0);
            if !nonzero {
                continue;
            }
            let multipoles = AesAtomicMultipoles {
                charges,
                dipoles: dip,
                quadrupoles: quad,
                damping: aes_parameters.damping,
                radii: aes_parameters.radii.clone(),
                pair_radii: Some(aes_parameters.pair_radii.clone()),
                dipole_kernel_scale: Some(aes_parameters.dipole_kernel_scale.clone()),
            };
            let tau = monomial_at::<D, ORDER, N>(position);
            // The charge channel reads the ENERGY variant, the dipole /
            // quadrupole channels the `_fock` variant — as `charge_stage` does.
            let (energy_variant, fock_variant) = match (
                self.periodic,
                self.geometry.lattice.as_ref(),
                self.geometry.cell.as_ref(),
            ) {
                // The periodic frozen-kernel Jet: the periodic Nymand–Linse split (damped short-range
                // images plus the Ewald long range) over the seeded rows,
                // `aes_atomic_multipole_energy_potential_periodic` as a Jet —
                // evaluated above, taken here.
                (Some(_), Some(_), Some(_)) => periodic_potentials
                    .get_mut(position)
                    .and_then(Option::take)
                    .ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "frozen kernel Jet: no periodic AES potential for coefficient \
                             position {position}"
                        ))
                    })?,
                (Some(_), _, _) => {
                    return Err(GxtbError::InvalidInput(
                        "frozen kernel Jet: a periodic engine on a seeded geometry without the \
                         lattice rows and the base cell"
                            .to_string(),
                    ));
                }
                (None, _, _) => (
                    aes_atomic_multipole_energy_potential_seeded(
                        &self.positions,
                        &multipoles,
                        &scales,
                        false,
                    ),
                    aes_atomic_multipole_energy_potential_seeded(
                        &self.positions,
                        &multipoles,
                        &scales,
                        true,
                    ),
                ),
            };
            for atom in 0..nat {
                charge_potential[atom] += tau * energy_variant.charge_potential[atom];
                for axis in 0..3 {
                    dipole_potential[atom][axis] += tau * fock_variant.dipole_potential[atom][axis];
                    for other in 0..3 {
                        quadrupole_potential[atom][axis][other] +=
                            tau * fock_variant.quadrupole_potential[atom][axis][other];
                    }
                }
            }
        }

        // --- the Fock: charge channel through the shell map ---------------
        let mut fock = JetMat::<D, ORDER, N>::zeros(self.nao);
        let v: Vec<Jet<D, ORDER, N>> = (0..self.nshell)
            .map(|shell| charge_potential[potential.shell_atoms[shell]])
            .collect();
        shell_potential_to_ao(
            &mut fock,
            &self.overlap,
            &potential.ao_shell,
            &v,
            charge_sign,
        );

        // --- dipole / quadrupole channels through the moment blocks
        // (`aes_multipole_fock_from_potential`).
        let dip_scale_flag = crate::diagnostics::flag("DIAG_AES_FOCK_DIPSCALE");
        let atoms = self.jet.molecule.atoms();
        let quad_adjoint =
            |v: &[[Jet<D, ORDER, N>; 3]; 3], row: usize, col: usize| -> Jet<D, ORDER, N> {
                if row == col {
                    let trace = v[0][0] + v[1][1] + v[2][2];
                    v[row][row] * 1.5 - trace * 0.5
                } else {
                    (v[row][col] + v[col][row]) * 1.5
                }
            };
        let mut add_block = |left: &ShellBasis,
                             right: &ShellBasis,
                             same_shell: bool,
                             coefficient: Jet<D, ORDER, N>,
                             block: &[Vec<Jet<D, ORDER, N>>]| {
            for row in 0..left.ao_count {
                let ao_row = left.ao_offset + row;
                for col in 0..right.ao_count {
                    let ao_col = right.ao_offset + col;
                    let value = coefficient * block[row][col];
                    *fock.at_mut(ao_row, ao_col) += value;
                    if !same_shell {
                        *fock.at_mut(ao_col, ao_row) += value;
                    }
                }
            }
        };
        let mut accumulate_fock = |left: &ShellBasis,
                                   right: &ShellBasis,
                                   same_shell: bool,
                                   target: usize,
                                   blocks: &[Vec<Vec<Jet<D, ORDER, N>>>],
                                   weight: f64|
         -> Result<()> {
            let signed = -weight;
            let dip_scale = if dip_scale_flag {
                view.aes_dip_scale_for_atom(atoms[target].atomic_number, target)?
            } else {
                1.0
            };
            for axis in 0..3 {
                let coefficient = dipole_potential[target][axis] * (signed * dip_scale);
                add_block(left, right, same_shell, coefficient, &blocks[axis]);
            }
            for (k, (row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                let coefficient = quad_adjoint(&quadrupole_potential[target], *row, *col) * signed;
                add_block(left, right, same_shell, coefficient, &blocks[3 + k]);
            }
            Ok(())
        };
        for ((left, right), blocks) in &pair_blocks {
            let (l, r) = (&shells[*left], &shells[*right]);
            if l.atom_index == r.atom_index {
                accumulate_fock(l, r, left == right, l.atom_index, &blocks.left_gauge, 1.0)?;
            } else {
                accumulate_fock(l, r, false, l.atom_index, &blocks.left_gauge, 0.5)?;
                let right_gauge = blocks
                    .right_gauge
                    .as_ref()
                    .expect("offsite pair has a right gauge");
                accumulate_fock(l, r, false, r.atom_index, right_gauge, 0.5)?;
            }
        }
        Ok(fock)
    }

    // -----------------------------------------------------------------------
    // Unified exchange
    // -----------------------------------------------------------------------

    /// The unified exchange (`exchange.unified`, the direct stage) and its
    /// λ-response (`exchange.vsh`), or `None` when the unified path is off.
    /// The unified exchange (direct stage, λ-response) with `density_taylor`
    /// in the density slot and the λ tuples from THIS engine's (total) shell
    /// charges — the closed-shell channel on the total density, and the three
    /// evaluations of the open-shell swap.
    fn exchange_over(
        &self,
        density_taylor: &[(usize, Matrix)],
    ) -> Result<Option<(JetMat<D, ORDER, N>, JetMat<D, ORDER, N>)>> {
        let potential = self.potential;
        let Some(inputs) = potential.unified_exchange_kernel_inputs(&self.q_shell_value) else {
            if potential.mfx_gamma.is_some()
                || potential.mfx_bocorr.is_some()
                || potential.ofx_lambda.is_some()
                || potential.ofx_kq.is_some()
            {
                return Err(GxtbError::NotImplemented {
                    feature: "the density-differentiated frozen Fock of the SPLIT exchange path \
                              (DIAG_SPLIT_KFOCK, or a partial MFX/BOCORR/OFX kernel set); only \
                              the production unified `kfock_unified` stage is expanded"
                        .to_string(),
                    stage: "the generic charge value paths (design §1.3: only the production unified exchange is \
                            expanded; the split path is a DIAGNOSTIC lever, not a roadmap \
                            item, and would be owned by that slice if it ever shipped)"
                        .to_string(),
                });
            }
            return Ok(None);
        };
        let (Some(base_lambda_ao), Some(kq_ao)) =
            (potential.ofx_lambda.as_ref(), potential.ofx_kq.as_ref())
        else {
            return Ok(None);
        };
        let view = self.view();
        let shells = &potential.shells;
        let nsh = self.nshell;
        let nat = self.nat;
        let ao_shell = &potential.ao_shell;
        let ao_atom = &inputs.ao_atom;
        let rep = &inputs.rep;

        // --- g_shell(t), k_atom(t): the MFX and BOCORR kernels ----------------
        // Molecular: `build_mfx_gamma` / `build_bocorr_kernel` on the home
        // distance. The periodic frozen-kernel Jet: on a cell the softmin image blend of the periodic
        // builders over the seeded lattice, through the frozen functional's
        // `exchange_kernels_jet`.
        // A molecular path direction that seeds the MFX hardness (`hubbard`)
        // or the BOCORR coefficient (`fock_cscale`) takes the frozen
        // functional's seeded kernels (the generic frozen-energy engine: molecular, home distance), the
        // same function the periodic branch uses; the unseeded molecular
        // route below is unchanged.
        let seeded_exchange = self.periodic.is_none()
            && (self.geometry.parameters.atom_hubbard_scale.is_some()
                || self.geometry.parameters.atom_fock_cscale_scale.is_some());
        let exchange_context = if seeded_exchange {
            Some(self.jet.molecular_context()?)
        } else {
            self.periodic
        };
        let (g_shell, k_atom) = match exchange_context {
            Some(context) => {
                let exchange_inputs = context.exchange.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "frozen kernel Jet: the periodic context carries no unified-exchange \
                         inputs while the state has the unified exchange"
                            .to_string(),
                    )
                })?;
                let kernels =
                    exchange_kernels_jet(context, exchange_inputs, &self.geometry, &self.q_shell)?;
                (kernels.g_shell, kernels.k_atom)
            }
            None => {
                // --- g_shell(t): the MFX kernel (`build_mfx_gamma`, molecular) -------
                let u_scale: f64 = crate::diagnostics::env_parse_or("DIAG_MFX_U_SCALE", 1.0);
                let mut hardness = Vec::with_capacity(nsh);
                for shell in shells {
                    let mut value = view.shell_hardness_exchange_for_atom(
                        shell.atomic_number,
                        shell.shell0,
                        shell.atom_index,
                    )?;
                    if value <= 1.0e-10 {
                        value =
                            view.hubbard_parameter_for_atom(shell.atomic_number, shell.atom_index)?;
                    }
                    let mut scale = u_scale;
                    if shell.atomic_number == 92
                        && shell.angular_momentum == 3
                        && let Some(f) = crate::diagnostics::env_value("DIAG_MFX_UF_HARDNESS")
                            .and_then(|v| v.parse::<f64>().ok())
                    {
                        scale *= f;
                    }
                    hardness.push(value * scale);
                }
                let offdiag: Vec<f64> = shells
                    .iter()
                    .map(|shell| view.offdiagonal_exchange_scaling(shell.angular_momentum))
                    .collect::<Result<_>>()?;
                let avg_exp: Vec<f64> = shells
                    .iter()
                    .map(|shell| {
                        view.exchange_averaging_exponent(shell.atomic_number, shell.shell0)
                    })
                    .collect::<Result<_>>()?;
                let exchange = view.exchange_globals()?;
                let alpha = exchange.alpha;
                let omega = exchange.omega;
                let c_diag = exchange.mfx_scalar_1;
                let k0 = exchange.mfx_scalar_2;
                let k1 = exchange.literal_4;
                let zero_onsite = crate::diagnostics::flag("DIAG_MFX_ZERO_ONSITE");
                let mut g_shell = vec![vec![Jet::<D, ORDER, N>::constant(0.0); nsh]; nsh];
                for i in 0..nsh {
                    g_shell[i][i] = Jet::<D, ORDER, N>::constant(alpha * c_diag * hardness[i]);
                    for j in (i + 1)..nsh {
                        let xi = avg_exp[i].max(avg_exp[j]);
                        let w =
                            mfx_shell_weight(hardness[i], hardness[j], offdiag[i], offdiag[j], xi);
                        let value = if shells[i].atom_index == shells[j].atom_index {
                            if zero_onsite {
                                Jet::<D, ORDER, N>::constant(0.0)
                            } else {
                                Jet::<D, ORDER, N>::constant(alpha * w)
                            }
                        } else {
                            let r0 = view.mfx_hubbard_exp_reference_distance(
                                shells[i].atomic_number,
                                shells[j].atomic_number,
                            )?;
                            let r = distance(
                                &self.positions[shells[i].atom_index],
                                &self.positions[shells[j].atom_index],
                            );
                            mfx_offsite_gamma_value(r, w, r0, alpha, omega, k0, k1)
                        };
                        g_shell[i][j] = value;
                        g_shell[j][i] = value;
                    }
                }
                // --- k_atom(t): the BOCORR kernel (`build_bocorr_kernel`, molecular) --
                let damping_scale = exchange.literal_5;
                let mut k_atom = vec![vec![Jet::<D, ORDER, N>::constant(0.0); nat]; nat];
                let atoms = self.jet.molecule.atoms();
                for i in 0..nat {
                    let zi = atoms[i].atomic_number;
                    let radius_i = view.fock_crad(zi)?;
                    let scale_i = view.fock_cscale_for_atom(zi, i)?;
                    for j in (i + 1)..nat {
                        let zj = atoms[j].atomic_number;
                        let radius_j = view.fock_crad(zj)?;
                        let scale_j = view.fock_cscale_for_atom(zj, j)?;
                        let r0 = gbocorr_pair_radius(radius_i, radius_j);
                        let reference_distance = view.fock_vdw_pair_reference_distance(zi, zj)?;
                        let coeff = gbocorr_pair_prefactor(scale_i, scale_j, 1.0);
                        let r = distance(&self.positions[i], &self.positions[j]);
                        let value = gbocorr_kernel(r, r0, reference_distance, coeff, damping_scale);
                        k_atom[i][j] = value;
                        k_atom[j][i] = value;
                    }
                }
                (g_shell, k_atom)
            }
        };
        for i in 0..nsh {
            for j in 0..nsh {
                check_value(
                    "MFX shell kernel",
                    g_shell[i][j].value(),
                    inputs.g_shell[(i, j)],
                )?;
            }
        }

        for i in 0..nat {
            for j in 0..nat {
                check_value(
                    "BOCORR atom kernel",
                    k_atom[i][j].value(),
                    inputs.k_atom[(i, j)],
                )?;
            }
        }

        // --- λ(t, s) and ri(t, s): the dynamic OFX coupling ------------------
        let mut base_shell_lambda = Matrix::zeros(nsh, nsh);
        for a in 0..nsh {
            for b in 0..nsh {
                base_shell_lambda[(a, b)] = base_lambda_ao[(rep[a], rep[b])];
            }
        }
        let kq_shell: Vec<f64> = rep.iter().map(|&ao| kq_ao[ao]).collect();
        let mut lambda = vec![vec![Jet::<D, ORDER, N>::constant(0.0); nsh]; nsh];
        for a in 0..nsh {
            for b in 0..nsh {
                let factor =
                    1.0 - (self.q_shell[a] * kq_shell[a] + self.q_shell[b] * kq_shell[b]) * 0.5;
                lambda[a][b] = factor * base_shell_lambda[(a, b)];
            }
        }
        for a in 0..nsh {
            for b in 0..nsh {
                check_value(
                    "dynamic OFX λ",
                    lambda[a][b].value(),
                    inputs.shell_lambda[(a, b)],
                )?;
            }
        }
        let ri: Vec<Jet<D, ORDER, N>> = (0..nsh)
            .map(|l| {
                let lang = shells[l].angular_momentum as f64;
                lambda[l][l] / (2.0 * (2.0 * lang + 1.0))
            })
            .collect();

        // --- the direct stage, expanded over coefficients --------------------
        // `kfock(P(t), S(t), Λ(t))` is linear in the density slot, linear in
        // the kernel tuple `Λ = (g, k, λ, ri)` and a homogeneous quadratic in
        // `S`, so its Taylor coefficient at ω is the finite sum over
        // `γ + β + δ = ω` of the density coefficient `P_γ` in the P slot, the
        // kernel tuple's coefficient `Λ_β`, and the S-quadratic expansion at
        // δ ([`quadratic_overlap_expansion`]) — every term a production
        // evaluation on Taylor coefficient matrices. (For the pair object
        // this enumerates the `(X, Λ0)`, `(P, Λ1)`, `(X, Λ1)` and `(P, Λ0)`
        // slots that used to be written out; the `Λ2 ≡ 0` of an affine λ is
        // no longer an assumption, its tuples are simply zero and skipped.)
        let taylor_shell = |m: &[Vec<Jet<D, ORDER, N>>], position: usize| -> Matrix {
            let mut out = Matrix::zeros(m.len(), m.len());
            for (i, row) in m.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    out[(i, j)] = value.taylor_coefficients()[position];
                }
            }
            out
        };
        let taylor_vec = |v: &[Jet<D, ORDER, N>], position: usize| -> Vec<f64> {
            v.iter()
                .map(|value| value.taylor_coefficients()[position])
                .collect()
        };
        let kernel_tuples: Vec<(Matrix, Matrix, Matrix, Vec<f64>)> = (0..N)
            .map(|position| {
                (
                    taylor_shell(&g_shell, position),
                    taylor_shell(&k_atom, position),
                    taylor_shell(&lambda, position),
                    taylor_vec(&ri, position),
                )
            })
            .collect();
        let tuple_is_zero = |tuple: &(Matrix, Matrix, Matrix, Vec<f64>)| {
            tuple.0.max_abs() == 0.0
                && tuple.1.max_abs() == 0.0
                && tuple.2.max_abs() == 0.0
                && tuple.3.iter().all(|v| *v == 0.0)
        };
        let nao = self.nao;
        let cap = self.max_degree;
        let mut direct_taylor: Vec<Vec<f64>> = vec![vec![0.0; nao * nao]; N];
        for (gamma, p_gamma) in density_taylor {
            let degree_gamma = degree_at::<D, ORDER, N>(*gamma);
            if degree_gamma > cap {
                continue;
            }
            for (beta, tuple) in kernel_tuples.iter().enumerate() {
                let degree_beta = degree_at::<D, ORDER, N>(beta);
                if degree_gamma + degree_beta > cap || tuple_is_zero(tuple) {
                    continue;
                }
                let Some(inner) = product_at::<D, ORDER, N>(*gamma, beta) else {
                    continue;
                };
                let (g, k, l, r) = tuple;
                let expansion = quadratic_overlap_expansion::<D, ORDER, N>(
                    &self.overlap_taylor,
                    cap - degree_gamma - degree_beta,
                    |s_arg| {
                        Ok(
                            kfock_unified(p_gamma, s_arg, g, k, l, r, ao_shell, ao_atom)?
                                .data()
                                .to_vec(),
                        )
                    },
                )?;
                for (delta, values) in &expansion {
                    let Some(omega) = product_at::<D, ORDER, N>(inner, *delta) else {
                        continue;
                    };
                    for (slot, v) in direct_taylor[omega].iter_mut().zip(values.iter()) {
                        *slot += v;
                    }
                }
            }
        }
        let mut direct = JetMat::<D, ORDER, N>::zeros(nao);
        for i in 0..nao {
            for j in 0..nao {
                *direct.at_mut(i, j) = jet_from_entries(
                    (0..N).map(|position| (position, direct_taylor[position][i * nao + j])),
                );
            }
        }

        // --- the λ-response (VSH) channel ------------------------------------
        // The λ-adjoint of `½⟨P(t), K_Λ[P(t)]⟩` is bilinear in the density
        // and a quadratic in `S`: the ordered pairs `(seed(P_γ1), P_γ2)` of
        // density coefficients through production's stage-kernel adjoint with
        // its two slots opened, expanded over `S` as the direct stage. (The
        // pair object's `(seed(P), X) + (seed(X), P)`, `(seed(X), X)` and
        // `(seed(P), P)` slots are the three degrees of this enumeration.)
        let mut vsh = JetMat::<D, ORDER, N>::zeros(nao);
        if !crate::diagnostics::env_flag("DIAG_UNIFIED_NO_VSH") {
            let (g0, k0m, l0, r0) = &kernel_tuples[0];
            let seeds: Vec<(usize, Matrix)> = density_taylor
                .iter()
                .map(|(gamma, m)| (*gamma, kfock_energy_stage_seed(m)))
                .collect();
            let adjoint = |seed: &Matrix, density: &Matrix, s_arg: &Matrix| -> Result<Vec<f64>> {
                let adjoints = kfock_stage_kernel_adjoints(
                    seed, density, s_arg, g0, k0m, l0, r0, ao_shell, ao_atom,
                )?;
                let mut lambda_total = adjoints.lambda;
                for (index, shell) in shells.iter().enumerate() {
                    let lang = shell.angular_momentum as f64;
                    lambda_total[(index, index)] += adjoints.ri[index] / (2.0 * (2.0 * lang + 1.0));
                }
                Ok(dynamic_ofx_lambda_response_potential(
                    &lambda_total,
                    &base_shell_lambda,
                    &kq_shell,
                ))
            };
            let mut vsh_taylor: Vec<Vec<f64>> = vec![vec![0.0; nsh]; N];
            for (gamma1, seed1) in &seeds {
                let degree1 = degree_at::<D, ORDER, N>(*gamma1);
                for (gamma2, p2) in density_taylor {
                    let degree2 = degree_at::<D, ORDER, N>(*gamma2);
                    if degree1 + degree2 > cap {
                        continue;
                    }
                    let Some(inner) = product_at::<D, ORDER, N>(*gamma1, *gamma2) else {
                        continue;
                    };
                    let expansion = quadratic_overlap_expansion::<D, ORDER, N>(
                        &self.overlap_taylor,
                        cap - degree1 - degree2,
                        |s_arg| adjoint(seed1, p2, s_arg),
                    )?;
                    for (delta, values) in &expansion {
                        let Some(omega) = product_at::<D, ORDER, N>(inner, *delta) else {
                            continue;
                        };
                        for (slot, v) in vsh_taylor[omega].iter_mut().zip(values.iter()) {
                            *slot += v;
                        }
                    }
                }
            }
            let v: Vec<Jet<D, ORDER, N>> = (0..nsh)
                .map(|shell| {
                    jet_from_entries((0..N).map(|position| (position, vsh_taylor[position][shell])))
                })
                .collect();
            shell_potential_to_ao(&mut vsh, &self.overlap, ao_shell, &v, -1.0);
        }
        Ok(Some((direct, vsh)))
    }
}

/// A value-slot check: the Jet's base-point value must reproduce the
/// production table it was built from.
fn check_value(what: &str, value: f64, reference: f64) -> Result<()> {
    let deviation = (value - reference).abs();
    if !(deviation <= VALUE_CHECK_TOL * reference.abs().max(1.0)) {
        return Err(GxtbError::InvalidInput(format!(
            "frozen kernel Jet: the Jet {what} value ({value:.17e}) does not reproduce the \
             production value ({reference:.17e}); deviation {deviation:.3e}"
        )));
    }
    Ok(())
}

/// The seed's shells must be the state's shells (same basis, same order).
fn check_shells(seed: &[ShellBasis], state: &[ShellBasis]) -> Result<()> {
    if seed.len() != state.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "frozen kernel Jet: seed shells".to_string(),
            expected: format!("{} shells (the state's)", state.len()),
            actual: format!("{} shells", seed.len()),
        });
    }
    for (index, (a, b)) in seed.iter().zip(state.iter()).enumerate() {
        let same = a.atom_index == b.atom_index
            && a.atomic_number == b.atomic_number
            && a.shell0 == b.shell0
            && a.angular_momentum == b.angular_momentum
            && a.ao_offset == b.ao_offset
            && a.ao_count == b.ao_count
            && a.exponents == b.exponents
            && a.coefficients.len() == b.coefficients.len()
            && a.coefficients
                .iter()
                .zip(b.coefficients.iter())
                .all(|(x, y)| (x - y).abs() <= 1.0e-13 * y.abs().max(1.0));
        if !same {
            return Err(GxtbError::InvalidInput(format!(
                "frozen kernel Jet: shell {index} of the Jet matrix builder seed is not shell {index} of \
                 the converged state (different basis or ordering)"
            )));
        }
    }
    Ok(())
}

/// Expand `F(S(t))` — `F` a homogeneous QUADRATIC in its matrix argument —
/// over the Taylor coefficients `(position, S_α)` of `S(t)`, from an evaluator
/// `f(S_arg)` of `F(S_arg)` returning a flat vector.
///
/// `F(S) = B(S, S)` with `B` the symmetric bilinear form, so
///
/// ```text
///   out_δ = Σ_{α1 + α2 = δ} B(S_α1, S_α2),
///   2 B(S_α1, S_α2) = F(S_α1 + S_α2) − F(S_α1) − F(S_α2)   (α1 ≠ α2),
///   B(S_α, S_α) = F(S_α),
/// ```
///
/// an identity of quadratic forms, exact in exact arithmetic; the two
/// products carry no cancellation beyond rounding (every term is
/// `O(|S_α1||S_α2|)`). Pairs whose degree sum exceeds `max_degree` are
/// skipped; `F(S_α)` is evaluated once per position. Returns
/// `(position of δ, out_δ)` for every δ reached.
fn quadratic_overlap_expansion<const D: usize, const ORDER: usize, const N: usize>(
    overlap_taylor: &[(usize, Matrix)],
    max_degree: usize,
    mut f: impl FnMut(&Matrix) -> Result<Vec<f64>>,
) -> Result<Vec<(usize, Vec<f64>)>> {
    let n = overlap_taylor.len();
    let degrees: Vec<usize> = overlap_taylor
        .iter()
        .map(|(p, _)| degree_at::<D, ORDER, N>(*p))
        .collect();
    let mut singles: Vec<Option<Vec<f64>>> = vec![None; n];
    let mut out: Vec<(usize, Vec<f64>)> = Vec::new();
    for a1 in 0..n {
        for a2 in a1..n {
            if degrees[a1] + degrees[a2] > max_degree {
                continue;
            }
            let Some(delta) = product_at::<D, ORDER, N>(overlap_taylor[a1].0, overlap_taylor[a2].0)
            else {
                continue;
            };
            if singles[a1].is_none() {
                singles[a1] = Some(f(&overlap_taylor[a1].1)?);
            }
            let contribution: Vec<f64> = if a1 == a2 {
                singles[a1].clone().expect("evaluated above")
            } else {
                if singles[a2].is_none() {
                    singles[a2] = Some(f(&overlap_taylor[a2].1)?);
                }
                let mut sum = overlap_taylor[a1].1.clone();
                sum.add_assign(&overlap_taylor[a2].1)?;
                let joint = f(&sum)?;
                let first = singles[a1].as_ref().expect("evaluated above");
                let second = singles[a2].as_ref().expect("evaluated above");
                joint
                    .iter()
                    .zip(first.iter())
                    .zip(second.iter())
                    .map(|((j, a), b)| j - a - b)
                    .collect()
            };
            match out.iter_mut().find(|(p, _)| *p == delta) {
                Some((_, acc)) => {
                    for (slot, v) in acc.iter_mut().zip(contribution.iter()) {
                        *slot += v;
                    }
                }
                None => out.push((delta, contribution)),
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod periodic_gates;
#[cfg(test)]
mod strain_pair_probe;
#[cfg(test)]
mod timing_probe;
#[cfg(test)]
mod timing_probe2;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// A distorted water (bohr): no symmetry plane, no equal bonds.
    fn distorted_water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.214, 1.611, 1.052],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.148, -1.372, 1.219],
                },
            ],
            0,
        )
        .expect("distorted water")
    }

    fn options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options
    }

    /// A deterministic symmetric direction of unit max-norm.
    fn direction(n: usize, seed: u64) -> Matrix {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut x = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let value = next();
                x[(i, j)] = value;
                x[(j, i)] = value;
            }
        }
        let scale = x.max_abs();
        x.scaled(1.0 / scale)
    }

    /// A distorted NH₂ radical (doublet): no symmetry, an open shell.
    fn distorted_nh2() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 7,
                    position: [0.021, -0.013, -0.071],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.842, 0.117, 0.352],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.612, 1.734, -0.208],
                },
            ],
            0,
            2,
        )
        .expect("NH2")
    }

    /// The open-shell frozen-kernel engine: the open-shell pair object. (i) The `[0,0]` density-derivative
    /// slot per spin is the coupled UCPHF kernel action `K^σ[X^α, X^β]`;
    /// (ii) the frozen `[0,0]` slots are the converged spin Focks and the
    /// frozen `[1,0]` slots the per-spin frozen Fock geometry columns of the
    /// unrestricted legs; (iii) `Σ_σ ⟨Y^σ, F^{(a)}_P[X]^σ⟩` is the open-shell
    /// density-Jet functional's `(1,1,1)` coefficient over `(a, s, u)` and
    /// (iv) `Σ_σ ⟨X^σ, F^{(ab)σ}_frozen⟩` its `(1,1,1)` coefficient over
    /// `(a, b, s)` — independent evaluations of the same open-shell physics.
    #[test]
    fn open_shell_pair_object_matches_the_ucphf_kernel_the_spin_geometry_and_the_functional() {
        use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
        use crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives;
        use crate::jet::builder::JetDirections;
        use crate::jet::seed::Direction;
        use crate::response::strain_frozen::FrozenContext;
        let calculator = calculator();
        let molecule = distorted_nh2();
        let options = options();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("UHF SCF");
        let p_alpha = generated.electronic_state.alpha_density.clone().expect("α");
        let p_beta = generated.electronic_state.beta_density.clone().expect("β");
        let f_alpha = generated.electronic_state.alpha_fock.clone().expect("F^α");
        let f_beta = generated.electronic_state.beta_fock.clone().expect("F^β");
        let mut total = p_alpha.clone();
        total.add_assign(&p_beta).expect("shape");
        let nao = total.nrows();
        let nat = molecule.len();
        let x_alpha = direction(nao, 7);
        let x_beta = direction(nao, 13);
        let y_alpha = direction(nao, 21);
        let y_beta = direction(nao, 29);
        let unit = |dof: usize| -> Vec<[f64; 3]> {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[dof / 3][dof % 3] = 1.0;
            pattern
        };
        let (a, b) = (1usize, 5usize);
        // (i) the kernel action (built first: it needs the potential mutably,
        // the engine below borrows the state for the rest of the gate).
        let (k_alpha, k_beta) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            &p_alpha,
            &p_beta,
            &x_alpha,
            &x_beta,
        )
        .expect("UCPHF kernel");
        let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &total);
        let (out_alpha, out_beta) = engine
            .fock_p_directions_unrestricted(&unit(a), &unit(b), &x_alpha, &x_beta)
            .expect("open-shell pair object");
        let max_diff = |m: &Matrix, r: &Matrix| -> f64 {
            let mut worst = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    worst = worst.max((m[(i, j)] - r[(i, j)]).abs());
                }
            }
            worst
        };
        let d_alpha = max_diff(out_alpha.derivative([0, 0]).expect("[0,0]"), &k_alpha);
        let d_beta = max_diff(out_beta.derivative([0, 0]).expect("[0,0]"), &k_beta);
        let k_scale = k_alpha.max_abs().max(k_beta.max_abs());
        eprintln!(
            "KERNEL_JET open shell [0,0]: K^α {d_alpha:.3e}, K^β {d_beta:.3e} on scale {k_scale:.3e}"
        );
        assert!(k_scale > 1.0e-3, "vacuous kernel action");
        assert!(d_alpha <= 1.0e-10 * k_scale && d_beta <= 1.0e-10 * k_scale);
        // (ii) the frozen slots.
        let s_alpha = max_diff(out_alpha.frozen_fock([0, 0]).expect("[0,0]"), &f_alpha);
        let s_beta = max_diff(out_beta.frozen_fock([0, 0]).expect("[0,0]"), &f_beta);
        let f_scale = f_alpha.max_abs().max(f_beta.max_abs());
        let (fr_alpha, fr_beta) = analytic_spin_fock_geometry_derivatives(
            &calculator,
            &molecule,
            &options,
            &generated,
            &p_alpha,
            &p_beta,
            a,
        )
        .expect("spin F_R");
        let r_alpha = max_diff(out_alpha.frozen_fock([1, 0]).expect("[1,0]"), &fr_alpha);
        let r_beta = max_diff(out_beta.frozen_fock([1, 0]).expect("[1,0]"), &fr_beta);
        let r_scale = fr_alpha.max_abs().max(fr_beta.max_abs());
        eprintln!(
            "KERNEL_JET open shell frozen [0,0] vs the spin Focks: α {s_alpha:.3e}, β {s_beta:.3e} \
             (scale {f_scale:.3e}); frozen [1,0] vs the spin F_R: α {r_alpha:.3e}, β {r_beta:.3e} \
             (scale {r_scale:.3e})"
        );
        assert!(s_alpha <= 1.0e-11 * f_scale && s_beta <= 1.0e-11 * f_scale);
        assert!(r_scale > 1.0e-2);
        assert!(r_alpha <= 1.0e-10 * r_scale && r_beta <= 1.0e-10 * r_scale);
        // (iii) and (iv): the open-shell density-Jet functional.
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &total)
            .expect("open-shell frozen context");
        let pairing = |fa: &Matrix, fb: &Matrix| {
            y_alpha.trace_product(fa).expect("shape") + y_beta.trace_product(fb).expect("shape")
        };
        let jet_value = pairing(
            out_alpha.derivative([1, 0]).expect("[1,0]"),
            out_beta.derivative([1, 0]).expect("[1,0]"),
        );
        let dirs = JetDirections::new(
            vec![
                Direction::Cartesian(unit(a)),
                Direction::Field([0.0; 3]),
                Direction::Field([0.0; 3]),
            ],
            3,
        )
        .expect("dirs");
        let geometry = context
            .seed()
            .seed_route_a::<3, 3, 20>(&dirs)
            .expect("Route-A seed");
        let (alpha_jet, beta_jet) = context
            .spin_density_jets::<3, 3, 20>(&[(1, &x_alpha, &x_beta), (2, &y_alpha, &y_beta)])
            .expect("spin density Jets");
        let frozen = context
            .on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)
            .expect("open-shell functional");
        let functional = frozen.total.derivative(&[1, 1, 1]).expect("(1,1,1)");
        eprintln!(
            "KERNEL_JET open shell [1,0]: Σ_σ⟨Y^σ, F^(a)_P[X]^σ⟩ {jet_value:+.12e} vs the \
             open-shell density-Jet functional {functional:+.12e}"
        );
        assert!(functional.abs() > 1.0e-6, "vacuous ⟨Y, F^(a)_P[X]⟩");
        assert!((jet_value - functional).abs() <= 1.0e-9 * functional.abs());
        let jet_ab = x_alpha
            .trace_product(out_alpha.frozen_fock([1, 1]).expect("[1,1]"))
            .expect("shape")
            + x_beta
                .trace_product(out_beta.frozen_fock([1, 1]).expect("[1,1]"))
                .expect("shape");
        let dirs_ab = JetDirections::new(
            vec![
                Direction::Cartesian(unit(a)),
                Direction::Cartesian(unit(b)),
                Direction::Field([0.0; 3]),
            ],
            3,
        )
        .expect("dirs");
        let geometry_ab = context
            .seed()
            .seed_route_a::<3, 3, 20>(&dirs_ab)
            .expect("Route-A seed");
        let (alpha_ab, beta_ab) = context
            .spin_density_jets::<3, 3, 20>(&[(2, &x_alpha, &x_beta)])
            .expect("spin density Jets");
        let frozen_ab = context
            .on_seed_with_spin_densities(&geometry_ab, &alpha_ab, &beta_ab)
            .expect("open-shell functional");
        let functional_ab = frozen_ab.total.derivative(&[1, 1, 1]).expect("(1,1,1)");
        eprintln!(
            "KERNEL_JET open shell frozen [1,1]: Σ_σ⟨X^σ, F^(ab)σ⟩ {jet_ab:+.12e} vs the \
             functional {functional_ab:+.12e}"
        );
        assert!(functional_ab.abs() > 1.0e-6, "vacuous ⟨X, F^(ab)⟩");
        assert!((jet_ab - functional_ab).abs() <= 1.0e-9 * functional_ab.abs());
        // The closed-shell entry refuses the open shell by name, and the
        // per-spin entry refuses a closed shell.
        let error = match engine.fock_p_coordinates(a, b, &x_alpha) {
            Ok(_) => panic!("the closed-shell entry must refuse an open shell"),
            Err(error) => error,
        };
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
    }

    /// The third-order FROZEN Fock of three distinct directions (the
    /// `fock([R,R,R])` seam arbitrary-order response's nuclear directions share): `⟨X, F^{(abc)}⟩`
    /// against the density-Jet frozen functional's `(1,1,1,1)` coefficient
    /// over `(a, b, c, s)` — an independent evaluation of the same physics —
    /// and `−Tr(W S^{(abc)})` against its Pulay sector; the objects are
    /// symmetric under a cyclic permutation of the three directions
    /// (measured on the unsymmetrized matrices, never symmetrized).
    #[test]
    fn frozen_triple_matches_the_density_jet_functional_and_is_permutation_symmetric() {
        use crate::jet::builder::JetDirections;
        use crate::jet::seed::Direction;
        use crate::response::strain_frozen::FrozenContext;
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let nao = density.nrows();
        let nat = molecule.len();
        let x = direction(nao, 11);
        let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
        let unit = |dof: usize| -> Vec<[f64; 3]> {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[dof / 3][dof % 3] = 1.0;
            pattern
        };
        let (a, b, c) = (1usize, 5usize, 7usize);
        let triple = engine
            .frozen_triple(&unit(a), &unit(b), &unit(c))
            .expect("F^(abc)");
        let jet_value = x.trace_product(&triple.fock).expect("shape");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("frozen context");
        let dirs = JetDirections::new(
            vec![
                Direction::Cartesian(unit(a)),
                Direction::Cartesian(unit(b)),
                Direction::Cartesian(unit(c)),
                Direction::Field([0.0; 3]),
            ],
            4,
        )
        .expect("dirs");
        let geometry = context
            .seed()
            .seed_route_a::<4, 4, 70>(&dirs)
            .expect("Route-A seed");
        let density_jet = context
            .density_jet::<4, 4, 70>(&[(3, &x)])
            .expect("density Jet");
        let frozen = context
            .on_seed_with_density(&geometry, &density_jet)
            .expect("frozen functional");
        let functional = frozen.total.derivative(&[1, 1, 1, 1]).expect("(1,1,1,1)");
        let weighted = crate::hessian::hessian_energy_weighted_density(&generated.electronic_state)
            .expect("W")
            .expect("W");
        let pulay = frozen
            .sectors
            .iter()
            .find(|sector| sector.name == "overlap.pulay")
            .expect("the Pulay sector")
            .energy
            .derivative(&[1, 1, 1, 0])
            .expect("(1,1,1,0)");
        let metric = -weighted.trace_product(&triple.overlap).expect("shape");
        let permuted = engine
            .frozen_triple(&unit(c), &unit(a), &unit(b))
            .expect("F^(cab)");
        let mut asym = 0.0_f64;
        let mut asym_s = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                asym = asym.max((triple.fock[(i, j)] - permuted.fock[(i, j)]).abs());
                asym_s = asym_s.max((triple.overlap[(i, j)] - permuted.overlap[(i, j)]).abs());
            }
        }
        eprintln!(
            "KERNEL_JET frozen triple ({a},{b},{c}): ⟨X, F^(abc)⟩ {jet_value:+.12e} vs the \
             density-Jet functional {functional:+.12e}; −Tr(W S^(abc)) {metric:+.12e} vs the \
             Pulay sector {pulay:+.12e}; cyclic asymmetry F {asym:.3e} (scale {:.3e}), S \
             {asym_s:.3e} (scale {:.3e})",
            triple.fock.max_abs(),
            triple.overlap.max_abs()
        );
        assert!(functional.abs() > 1.0e-6, "vacuous ⟨X, F^(abc)⟩");
        assert!(
            (jet_value - functional).abs() <= 1.0e-8 * functional.abs(),
            "⟨X, F^(abc)⟩ {jet_value:+.12e} vs {functional:+.12e}"
        );
        assert!(pulay.abs() > 1.0e-6, "vacuous Pulay triple");
        assert!(
            (metric - pulay).abs() <= 1.0e-8 * pulay.abs(),
            "−Tr(W S^(abc)) {metric:+.12e} vs {pulay:+.12e}"
        );
        assert!(asym <= 1.0e-10 * triple.fock.max_abs());
        assert!(asym_s <= 1.0e-10 * triple.overlap.max_abs());
    }

    /// The `[0, 0]` slot of every computed channel summed is the production
    /// kernel action `K[X]` (the s-derivative at the base geometry): the
    /// whole-engine value gate of every channel formula.
    #[test]
    fn the_s_derivative_at_the_base_geometry_is_the_production_kernel_action() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let nao = density.nrows();
        let x = direction(nao, 7);
        let reference = cpscf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            &x,
        )
        .expect("production kernel");
        let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
        let result = engine.fock_p_coordinates(0, 4, &x).expect("fock_p");
        let value = result.derivative([0, 0]).expect("[0,0]");
        let scale = reference.max_abs();
        let mut worst = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst = worst.max((value[(i, j)] - reference[(i, j)]).abs());
            }
        }
        eprintln!(
            "KERNEL_JET value slot vs production K[X]: max |Δ| = {worst:.3e} (scale {scale:.3e})"
        );
        assert!(scale > 1.0e-3, "vacuous: |K[X]| = {scale:.3e}");
        assert!(
            worst <= 1.0e-11 * scale,
            "the s-derivative at t = 0 must be the production kernel action: {worst:.3e}"
        );
        // Every computed channel is non-vacuous on this fixture and every
        // proven-zero channel is exactly zero.
        for channel in &result.channels {
            let largest = channel
                .derivatives
                .iter()
                .map(Matrix::max_abs)
                .fold(0.0_f64, f64::max);
            match channel.status {
                ChannelStatus::Computed => {
                    assert!(
                        largest > 0.0,
                        "{}: computed but identically zero",
                        channel.id
                    );
                }
                _ => assert_eq!(largest, 0.0, "{}: must be exactly zero", channel.id),
            }
        }
    }

    /// The CH₃ radical geometry as a CLOSED-SHELL reference (the cation,
    /// charge +1, singlet): a second fixture with a carbon centre, no
    /// symmetry element, and every channel of the default model active.
    fn ch3_closed_shell() -> Molecule {
        let atom = |z: u8, position: [f64; 3]| Atom {
            atomic_number: z,
            position,
        };
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.02, -0.01, 0.06]),
                atom(1, [2.05, 0.11, -0.04]),
                atom(1, [-1.00, 1.76, 0.02]),
                atom(1, [-1.06, -1.73, -0.01]),
            ],
            1,
            1,
        )
        .expect("CH3+")
    }

    /// Deliverable-1 gate: `Tr(Y · F^{(a)}_P[X]) == ½ B_{R,a}(X, Y)` for every
    /// Cartesian coordinate `a`, against `kernel_geometry`'s native bilinear
    /// form (design §5: `Tr(P^b F^{(R)}_P[P^c]) = ½ B_R(P^b, P^c)`), on the
    /// given fixture and options, with the symmetry
    /// `Tr(Y F_P[X]) = Tr(X F_P[Y])` asserted on the non-symmetrized object.
    /// Returns the worst relative error and the reference scale.
    fn first_order_gate(
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        label: &str,
    ) -> (f64, f64) {
        use crate::response::kernel_geometry::coupling_geometry_bilinear;
        let calculator = calculator();
        let generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let nao = density.nrows();
        let x = direction(nao, 3);
        let y = direction(nao, 5);
        let bilinear =
            coupling_geometry_bilinear(&calculator, molecule, options, &generated, &x, &y)
                .expect("kernel-geometry bilinear form");
        let engine = FrozenKernelJet::new(&calculator, molecule, options, &generated, &density);
        let ndof = 3 * molecule.len();
        let scale = bilinear.iter().fold(0.0_f64, |m, v| m.max(0.5 * v.abs()));
        let mut worst = 0.0_f64;
        let mut worst_symmetry = 0.0_f64;
        for a in 0..ndof {
            let fp_x = engine
                .fock_p_coordinates(a, a, &x)
                .expect("fock_p([R_a],[X])");
            let fp_y = engine
                .fock_p_coordinates(a, a, &y)
                .expect("fock_p([R_a],[Y])");
            let f_x = fp_x.derivative([1, 0]).expect("[1,0]");
            let f_y = fp_y.derivative([1, 0]).expect("[1,0]");
            let trace_yx = y.trace_product(f_x).expect("trace");
            let trace_xy = x.trace_product(f_y).expect("trace");
            let reference = 0.5 * bilinear[a];
            let error = (trace_yx - reference).abs();
            let symmetry = (trace_yx - trace_xy).abs();
            eprintln!(
                "FOCK_P {label} a={a}: Tr(Y F_P[X]) = {trace_yx:+.12e}  ½B = {reference:+.12e}  \
                 |Δ| = {error:.3e}  |Tr(YF[X]) − Tr(XF[Y])| = {symmetry:.3e}"
            );
            worst = worst.max(error);
            worst_symmetry = worst_symmetry.max(symmetry);
            // The registry contract: degree ≤ 1 channels are exactly zero,
            // every computed channel is non-vacuous.
            for term in term_registry() {
                let channel = fp_x
                    .channel(term.id)
                    .expect("every registry term is classified");
                let largest = channel
                    .derivatives
                    .iter()
                    .map(Matrix::max_abs)
                    .fold(0.0_f64, f64::max);
                match term.density_polynomial_degree {
                    Some(degree) if degree <= 1 => {
                        assert!(
                            matches!(channel.status, ChannelStatus::ProvenZero(_)),
                            "{}: degree {degree} must be a proven zero, got {:?}",
                            term.id,
                            channel.status
                        );
                        assert_eq!(largest, 0.0, "{}: must be exactly zero", term.id);
                    }
                    _ => match channel.status {
                        ChannelStatus::Computed => assert!(
                            largest > 0.0,
                            "{}: computed but identically zero on {label}",
                            term.id
                        ),
                        ChannelStatus::ProvenZero(_)
                        | ChannelStatus::FoldedInto(_)
                        | ChannelStatus::Inactive => {
                            assert_eq!(largest, 0.0, "{}: must be exactly zero", term.id);
                        }
                    },
                }
            }
        }
        eprintln!(
            "FOCK_P {label}: worst |Δ| = {worst:.3e} (scale {scale:.3e}, rel {:.3e}); worst \
             symmetry {worst_symmetry:.3e}",
            worst / scale
        );
        assert!(
            scale > 1.0e-3,
            "{label}: vacuous fixture, scale {scale:.3e}"
        );
        assert!(
            worst <= 1.0e-10 * scale,
            "{label}: F^(a)_P[X] vs kernel_geometry: {worst:.3e} > 1e-10 × {scale:.3e}"
        );
        assert!(
            worst_symmetry <= 1.0e-10 * scale,
            "{label}: Tr(Y F_P[X]) − Tr(X F_P[Y]) = {worst_symmetry:.3e}"
        );
        (worst / scale, scale)
    }

    /// The first-order entries (`Jet<2, 2, 6>`, `Jet<3, 2, 10>`,
    /// `Jet<2, 3, 10>`, operators left out) return the slots of the pair
    /// object, closed shell and per spin.
    #[test]
    fn the_first_order_entries_are_slots_of_the_pair_object() {
        let calculator = calculator();
        let close = |label: &str, a: &Matrix, b: &Matrix| {
            let mut worst = 0.0_f64;
            for i in 0..a.nrows() {
                for j in 0..a.ncols() {
                    worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
                }
            }
            assert!(b.max_abs() > 1.0e-4, "{label}: vacuous ({:.2e})", b.max_abs());
            assert!(
                worst <= 1.0e-12 * b.max_abs().max(1.0),
                "{label}: {worst:.3e} on {:.3e}",
                b.max_abs()
            );
        };
        let unit = |nat: usize, coordinate: usize| {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        };

        let water = distorted_water();
        let generated = calculator
            .generate_scf_state(&water, options())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let (x, y) = (direction(density.nrows(), 3), direction(density.nrows(), 5));
        let settings = options();
        let engine = FrozenKernelJet::new(&calculator, &water, &settings, &generated, &density);
        for coordinate in [0, 5] {
            let pattern = unit(water.len(), coordinate);
            let of_x = engine
                .fock_p_coordinates(coordinate, coordinate, &x)
                .expect("pair object of X");
            let of_y = engine
                .fock_p_coordinates(coordinate, coordinate, &y)
                .expect("pair object of Y");
            let (kx, ky) = (
                of_x.derivative([1, 0]).expect("slot"),
                of_y.derivative([1, 0]).expect("slot"),
            );
            let one = engine
                .kernel_first_order(&pattern, KernelDirection::Closed(&x))
                .expect("one direction");
            close("water K[X]", &one[0], kx);
            let (px, py) = engine
                .kernel_first_order_pair(
                    &pattern,
                    KernelDirection::Closed(&x),
                    KernelDirection::Closed(&y),
                )
                .expect("two directions");
            close("water pair K[X]", &px[0], kx);
            close("water pair K[Y]", &py[0], ky);
            let row = engine
                .kernel_and_second_first_order(&pattern, KernelDirection::Closed(&x))
                .expect("second");
            close("water row K[X]", &row.kernel[0], kx);
            close(
                "water g[X, X]",
                &row.second[0],
                of_x.g_geometry([1, 0]).expect("slot"),
            );
            close(
                "water VSH g[X, X]",
                &row.vsh_second,
                &of_x.channel("exchange.vsh").expect("channel").second_density[1],
            );
        }

        let radical = distorted_nh2();
        let generated = calculator
            .generate_scf_state(&radical, options())
            .expect("NH2 SCF");
        let state = &generated.electronic_state;
        let mut density = state.alpha_density.clone().expect("P^α");
        density
            .add_assign(state.beta_density.as_ref().expect("P^β"))
            .expect("shape");
        let (xa, xb) = (direction(density.nrows(), 3), direction(density.nrows(), 5));
        let (ya, yb) = (direction(density.nrows(), 7), direction(density.nrows(), 9));
        let engine = FrozenKernelJet::new(&calculator, &radical, &settings, &generated, &density);
        let pattern = unit(radical.len(), 4);
        let (alpha, beta) = engine
            .fock_p_directions_unrestricted(&pattern, &pattern, &xa, &xb)
            .expect("pair object of X");
        let (of_ya, of_yb) = engine
            .fock_p_directions_unrestricted(&pattern, &pattern, &ya, &yb)
            .expect("pair object of Y");
        let row = engine
            .kernel_and_second_first_order(&pattern, KernelDirection::Spin(&xa, &xb))
            .expect("second");
        let (px, py) = engine
            .kernel_first_order_pair(
                &pattern,
                KernelDirection::Spin(&xa, &xb),
                KernelDirection::Spin(&ya, &yb),
            )
            .expect("two directions");
        for (spin, (x_pair, y_pair)) in [(&alpha, &of_ya), (&beta, &of_yb)].into_iter().enumerate()
        {
            let kx = x_pair.derivative([1, 0]).expect("slot");
            close("NH2 row K[X]", &row.kernel[spin], kx);
            close("NH2 pair K[X]", &px[spin], kx);
            close(
                "NH2 pair K[Y]",
                &py[spin],
                y_pair.derivative([1, 0]).expect("slot"),
            );
            close(
                "NH2 g[X, X]",
                &row.second[spin],
                x_pair.g_geometry([1, 0]).expect("slot"),
            );
        }
        assert!(
            engine
                .kernel_first_order(&pattern, KernelDirection::Closed(&xa))
                .is_err(),
            "a closed-shell direction on an open-shell reference"
        );
    }

    #[test]
    fn first_order_matches_kernel_geometry_on_distorted_water() {
        first_order_gate(&distorted_water(), &options(), "water (all channels)");
    }

    #[test]
    fn first_order_matches_kernel_geometry_on_ch3_closed_shell() {
        first_order_gate(&ch3_closed_shell(), &options(), "CH3+ (all channels)");
    }

    /// The charge family and repulsion alone (AES, D4 and the exchange off):
    /// a second channel subset so that a compensating error between channel
    /// groups cannot hide behind the all-channel total.
    #[test]
    fn first_order_matches_kernel_geometry_without_aes_d4_exchange() {
        let mut options = options();
        options.include_aes = false;
        options.include_d4 = false;
        options.include_ofx = false;
        options.include_mfx = false;
        options.include_mfx_bocorr = false;
        first_order_gate(
            &distorted_water(),
            &options,
            "water (charge family + repulsion)",
        );
    }

    /// The frozen Fock Hessian Jet gate — the frozen (`s⁰`) slot. (i) `[0,0]` is the CONVERGED
    /// production Fock (every term: H0, ACP, the anisotropy, the charge
    /// family, D4, AES, the exchange direct and λ-response stages);
    /// (ii) `[1,0]` is the analytic frozen Fock geometry column `F_R`
    /// (`hessian::fock_geometry`); (iii) `[1,1]` — the frozen Fock HESSIAN
    /// matrix — contracted with a random symmetric `Y` is the density-Jet
    /// frozen functional's `[t_a t_b s]` coefficient (`strain_frozen`, an
    /// independent evaluation of the same physics), for a mixed and a
    /// diagonal pair; the matrix is symmetric, asserted unsymmetrized.
    #[test]
    fn frozen_slot_matches_the_fock_its_geometry_column_and_the_density_jet_functional() {
        use crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for;
        use crate::jet::builder::JetDirections;
        use crate::jet::seed::Direction;
        use crate::response::strain_frozen::FrozenContext;
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let fock = generated.electronic_state.fock.clone().expect("Fock");
        let nao = density.nrows();
        let nat = molecule.len();
        let x = direction(nao, 7);
        let y = direction(nao, 19);
        let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
        let (a, b) = (1usize, 5usize);
        let fp = engine.fock_p_coordinates(a, b, &x).expect("fock_p");
        // (i) the value slot is the converged Fock.
        let f0 = fp.frozen_fock([0, 0]).expect("[0,0]");
        let scale = fock.max_abs();
        let mut worst = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst = worst.max((f0[(i, j)] - fock[(i, j)]).abs());
            }
        }
        let mut per_channel = String::new();
        for channel in &fp.channels {
            let m = channel.frozen[0].max_abs();
            if m > 0.0 {
                per_channel += &format!(" {}={m:.2e}", channel.id);
            }
        }
        eprintln!(
            "KERNEL_JET frozen [0,0] vs the converged Fock: {worst:.3e} on scale {scale:.3e};{per_channel}"
        );
        assert!(scale > 1.0e-1);
        assert!(
            worst <= 1.0e-11 * scale,
            "frozen [0,0] vs Fock: {worst:.3e} > 1e-11 × {scale:.3e}"
        );
        // (ii) the first-order slot is F_R.
        let f_r = analytic_fock_geometry_derivatives_for(
            &calculator,
            &molecule,
            &options,
            &generated,
            &density,
            &[a],
        )
        .expect("F_R")
        .remove(0);
        let f1 = fp.frozen_fock([1, 0]).expect("[1,0]");
        let scale1 = f_r.max_abs();
        let mut worst1 = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst1 = worst1.max((f1[(i, j)] - f_r[(i, j)]).abs());
            }
        }
        eprintln!("KERNEL_JET frozen [1,0] vs F_R: {worst1:.3e} on scale {scale1:.3e}");
        assert!(scale1 > 1.0e-2);
        assert!(
            worst1 <= 1.0e-10 * scale1,
            "frozen [1,0] vs F_R: {worst1:.3e} > 1e-10 × {scale1:.3e}"
        );
        // (iii) the Hessian slot against the density-Jet functional.
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("frozen context");
        let unit = |dof: usize| -> Direction {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[dof / 3][dof % 3] = 1.0;
            Direction::Cartesian(pattern)
        };
        for (aa, bb) in [(a, b), (b, b)] {
            let fp_ab = engine.fock_p_coordinates(aa, bb, &x).expect("fock_p");
            let f_ab = fp_ab.frozen_fock([1, 1]).expect("[1,1]");
            let jet_value = y.trace_product(f_ab).expect("shape");
            let dirs = JetDirections::new(vec![unit(aa), unit(bb), Direction::Field([0.0; 3])], 3)
                .expect("dirs");
            let geometry = context
                .seed()
                .seed_route_a::<3, 3, 20>(&dirs)
                .expect("Route-A seed");
            let density_jet = context
                .density_jet::<3, 3, 20>(&[(2, &y)])
                .expect("density Jet");
            let frozen = context
                .on_seed_with_density(&geometry, &density_jet)
                .expect("frozen functional");
            let functional = frozen.total.derivative(&[1, 1, 1]).expect("(1,1,1)");
            let mut asym = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    asym = asym.max((f_ab[(i, j)] - f_ab[(j, i)]).abs());
                }
            }
            eprintln!(
                "KERNEL_JET frozen [1,1] ({aa},{bb}): ⟨Y, F^(ab)⟩ slot {jet_value:+.12e} density-Jet \
                 functional {functional:+.12e}; asymmetry {asym:.3e} on scale {:.3e}",
                f_ab.max_abs()
            );
            assert!(functional.abs() > 1.0e-6, "vacuous ⟨Y, F^(ab)⟩");
            assert!(
                (jet_value - functional).abs() <= 1.0e-9 * functional.abs(),
                "⟨Y, F^(ab)⟩ ({aa},{bb}): {jet_value:+.12e} vs {functional:+.12e}"
            );
            assert!(asym <= 1.0e-12 * f_ab.max_abs().max(1.0e-300));
        }
    }

    /// The kernel-Jet second-order slot gate — the `s²` slot. (i) `[0,0]` is the production `g[X, X]`
    /// (`restricted_g_bilinear`), every channel and the hand-expanded exchange
    /// included; (ii) `[1,0]` — `g^{(a)}[X, X]` — against the density-Jet
    /// frozen functional (`strain_frozen`, an independent evaluation of the
    /// same physics): `⟨W, g^{(a)}[X,X]⟩ = ∂_a ∂_s ∂²_u E[P + sW + uX]`.
    /// The object is symmetric, asserted on the unsymmetrized matrix.
    #[test]
    fn second_density_slot_matches_g_bilinear_and_the_density_jet_functional() {
        use crate::jet::builder::JetDirections;
        use crate::jet::seed::Direction;
        use crate::response::strain_frozen::FrozenContext;
        use crate::response::third_derivative::restricted_g_bilinear;
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let nao = density.nrows();
        let nat = molecule.len();
        let x = direction(nao, 7);
        let w = direction(nao, 13);
        let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
        let a = 4usize;
        let fp = engine.fock_p_coordinates(a, a, &x).expect("fock_p");
        // (i) the value slot of the s² read-out is g[X, X].
        let g_ref = restricted_g_bilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            &options,
            &x,
            &x,
        )
        .expect("g[X,X]");
        let g_jet = fp.g_geometry([0, 0]).expect("[0,0] s² slot");
        let scale = g_ref.max_abs();
        assert!(scale > 1.0e-6, "vacuous g[X,X]: {scale:.3e}");
        let mut worst = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst = worst.max((g_jet[(i, j)] - g_ref[(i, j)]).abs());
            }
        }
        eprintln!(
            "KERNEL_JET g[X,X] (s² slot) vs restricted_g_bilinear: {worst:.3e} on scale {scale:.3e}"
        );
        assert!(
            worst <= 1.0e-10 * scale,
            "g[X,X] from the s² slot: {worst:.3e} > 1e-10 × {scale:.3e}"
        );
        // (ii) the geometry derivative of g against the density-Jet functional.
        let g_a = fp.g_geometry([1, 0]).expect("[1,0] s² slot");
        let jet_value = w.trace_product(g_a).expect("shape");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("frozen context");
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[a / 3][a % 3] = 1.0;
        let dirs = JetDirections::new(
            vec![
                Direction::Cartesian(pattern),
                Direction::Field([0.0; 3]),
                Direction::Field([0.0; 3]),
            ],
            4,
        )
        .expect("dirs");
        let geometry = context
            .seed()
            .seed_route_a::<3, 4, 35>(&dirs)
            .expect("Route-A seed");
        let density_jet = context
            .density_jet::<3, 4, 35>(&[(1, &w), (2, &x)])
            .expect("density Jet");
        let frozen = context
            .on_seed_with_density(&geometry, &density_jet)
            .expect("frozen functional over the density Jet");
        let functional_value = frozen.total.derivative(&[1, 1, 2]).expect("(1,1,2)");
        eprintln!(
            "KERNEL_JET ⟨W, g^(a)[X,X]⟩: s² slot {jet_value:+.12e} density-Jet functional \
             {functional_value:+.12e}"
        );
        assert!(
            functional_value.abs() > 1.0e-8,
            "vacuous ⟨W, g^(a)[X,X]⟩ = {functional_value:.3e}"
        );
        assert!(
            (jet_value - functional_value).abs() <= 1.0e-9 * functional_value.abs(),
            "⟨W, g^(a)[X,X]⟩: s² slot {jet_value:+.12e} vs density-Jet functional \
             {functional_value:+.12e}"
        );
        let mut asym = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                asym = asym.max((g_a[(i, j)] - g_a[(j, i)]).abs());
            }
        }
        assert!(
            asym <= 1.0e-12 * g_a.max_abs().max(1.0e-300),
            "g^(a)[X,X] asymmetry {asym:.3e}"
        );
    }

    /// The object is symmetric (never symmetrized) and symmetric in the two
    /// seeded directions.
    #[test]
    fn the_object_is_symmetric_and_direction_symmetric() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let nao = density.nrows();
        let x = direction(nao, 11);
        let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
        let ab = engine.fock_p_coordinates(1, 5, &x).expect("fock_p (a, b)");
        let ba = engine.fock_p_coordinates(5, 1, &x).expect("fock_p (b, a)");
        let f_ab = ab.derivative([1, 1]).expect("[1,1]");
        let f_ba = ba.derivative([1, 1]).expect("[1,1]");
        let scale = f_ab.max_abs();
        assert!(scale > 1.0e-4, "vacuous: |F^(ab)_P[X]| = {scale:.3e}");
        let mut worst_sym = 0.0_f64;
        let mut worst_ab = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst_sym = worst_sym.max((f_ab[(i, j)] - f_ab[(j, i)]).abs());
                worst_ab = worst_ab.max((f_ab[(i, j)] - f_ba[(i, j)]).abs());
            }
        }
        eprintln!(
            "KERNEL_JET F^(ab)_P[X]: asymmetry {worst_sym:.3e}, (ab)−(ba) {worst_ab:.3e} (scale {scale:.3e})"
        );
        assert!(worst_sym <= 1.0e-12 * scale);
        assert!(worst_ab <= 1.0e-12 * scale);
        // The first-order slots of the two calls name the same coordinates.
        let a_first = ab.derivative([1, 0]).expect("[1,0]");
        let a_second = ba.derivative([0, 1]).expect("[0,1]");
        let mut worst_first = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst_first = worst_first.max((a_first[(i, j)] - a_second[(i, j)]).abs());
            }
        }
        assert!(worst_first <= 1.0e-12 * a_first.max_abs().max(1.0e-300));
    }

    /// The excited-state Hessian triplet spike (b): `K^{T,(b)}[D] = 2·direct^{(b)}[D]` (the
    /// `exchange.unified` channel alone; `W` absent on the closed-shell water
    /// fixture) and `g^{T,(b)}[D,D] = 2·vsh^{(b)}[D]` (the `exchange.vsh`
    /// `s²` slot alone) against the frozen-density Richardson FD of
    /// `apply_triplet_kernel` / `triplet_g_matrix` at fixed `(P, D)`.
    #[test]
    fn triplet_kernel_geometry_matches_frozen_fd() {
        use crate::response::kernel::apply_triplet_kernel;
        use crate::response::third_derivative::triplet_g_matrix;
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let nao = density.nrows();
        let d_sym = direction(nao, 7);
        let b = 4usize;
        let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
        let fp = engine.fock_p_coordinates(b, b, &d_sym).expect("fock_p");
        // Closed-shell direct-channel reading (shown below to be the WRONG
        // object for the triplet: it carries the P-through-λ chain).
        let direct_geo = fp
            .channel("exchange.unified")
            .expect("exchange.unified channel")
            .derivatives[1]
            .clone();
        let closed_shell_guess = direct_geo.scaled(2.0);
        // Triplet via the spin-resolved embedding: (P/2,P/2) base with
        // (+D,−D) directions, α channel (exact by the kernel identity
        // `K^T[D] = K^α[D,−D]` at (P/2,P/2)).
        let half = density.scaled(0.5);
        let minus_d = d_sym.scaled(-1.0);
        let mut fake = generated.clone();
        fake.electronic_state.alpha_density = Some(half.clone());
        fake.electronic_state.beta_density = Some(half.clone());
        if let Some(fock) = generated.electronic_state.fock.clone() {
            fake.electronic_state.alpha_fock = Some(fock.clone());
            fake.electronic_state.beta_fock = Some(fock);
        }
        let nat = molecule.len();
        let unit = |coordinate: usize| -> Vec<[f64; 3]> {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        };
        let engine_spin = FrozenKernelJet::new(&calculator, &molecule, &options, &fake, &density);
        let (alpha_out, _beta_out) = engine_spin
            .fock_p_directions_unrestricted(&unit(b), &unit(b), &d_sym, &minus_d)
            .expect("spin-resolved triplet geometry");
        let analytic_k = alpha_out.derivative([1, 0]).expect("[1,0]").clone();
        {
            let mut worst_guess = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    worst_guess =
                        worst_guess.max((closed_shell_guess[(i, j)] - analytic_k[(i, j)]).abs());
                }
            }
            eprintln!(
                "the excited-state Hessian triplet spike: |2·direct_closed − K^T_spin| {worst_guess:.3e} (proves the P-chain contamination)"
            );
        }
        let spin_status = fp
            .channel("spin")
            .map(|c| format!("{:?}", c.status))
            .unwrap_or_else(|| "no spin channel".to_string());
        eprintln!("the excited-state Hessian triplet spike: spin channel status {spin_status}");
        // Triplet g^(b) = closed-shell VSH s² directly (its value is already
        // 2·vsh(D), the whole triplet g — no P-chain, no extra scaling).
        // The spin-resolved s² slot (4×, i.e. 8·vsh^(b) vs 2·vsh^(b)) is
        // measured alongside to pin the factor.
        let vsh_closed = fp
            .channel("exchange.vsh")
            .expect("exchange.vsh channel")
            .second_density[1]
            .clone();
        let analytic_g = vsh_closed;
        {
            let spin_g = alpha_out.g_geometry([1, 0]).expect("[1,0] s²").clone();
            let mut worst_factor = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    worst_factor =
                        worst_factor.max((spin_g[(i, j)] - 4.0 * analytic_g[(i, j)]).abs());
                }
            }
            eprintln!(
                "the excited-state Hessian triplet spike: |spin-s² − 4·closed-vsh| {worst_factor:.3e} (pins the 4× factor)"
            );
        }
        let k_scale = analytic_k.max_abs();
        let g_scale = analytic_g.max_abs();
        eprintln!(
            "the excited-state Hessian triplet spike: |K^T,(b)| {k_scale:.3e}, |g^T,(b)| {g_scale:.3e}"
        );
        // Value-slot control: 2·direct[D] vs apply_triplet_kernel(D) at the
        // reference geometry (must agree if the channel reading is right).
        {
            let direct_val = fp
                .channel("exchange.unified")
                .expect("exchange.unified channel")
                .derivatives[0]
                .clone()
                .scaled(2.0);
            let kval = apply_triplet_kernel(
                &generated.electronic_state,
                &generated.scc_potential,
                &d_sym,
            )
            .expect("K^T value");
            let mut worst_val = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    worst_val = worst_val.max((direct_val[(i, j)] - kval[(i, j)]).abs());
                }
            }
            eprintln!(
                "the excited-state Hessian triplet spike value control: |2·direct[D]-K^T[D]| {worst_val:.3e} on scale {:.3e}",
                kval.max_abs()
            );
            // Deeper: Jet direct vs unified direct at the same (P, D).
            {
                use crate::scf::mulliken_shell_charges;
                let q_base = mulliken_shell_charges(
                    &generated.scc_potential.reference_shell_populations,
                    &density,
                    &generated.scc_potential.overlap,
                    &generated.scc_potential.ao_shell,
                )
                .expect("q");
                let uni = generated
                    .scc_potential
                    .unified_exchange_components(&d_sym, &q_base)
                    .expect("uni")
                    .expect("exchange on");
                let mut worst_uni = 0.0_f64;
                let direct_unscaled = fp
                    .channel("exchange.unified")
                    .expect("exchange.unified channel")
                    .derivatives[0]
                    .clone();
                for i in 0..nao {
                    for j in 0..nao {
                        worst_uni = worst_uni
                            .max((direct_unscaled[(i, j)] - uni.direct_fock[(i, j)]).abs());
                    }
                }
                eprintln!(
                    "the excited-state Hessian triplet spike direct control: |Jet-direct - uni-direct| {worst_uni:.3e} on scale {:.3e}",
                    uni.direct_fock.max_abs()
                );
            }
        }
        assert!(k_scale > 1.0e-6, "vacuous K^T,(b) {k_scale:.3e}");
        assert!(g_scale > 1.0e-9, "vacuous g^T,(b) {g_scale:.3e}");
        // Frozen-density FD: displaced SCF for the geometry tables, kernel
        // evaluated at the FROZEN (P, D).
        let frozen_kernel_at = |coordinate: usize, step: f64| -> crate::matrix::Matrix {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += step;
            let moved = crate::molecule::Molecule::new(atoms, 0).expect("displaced");
            let mut shifted = calculator
                .generate_scf_state(&moved, options.clone())
                .expect("displaced SCF");
            // Freeze the base density: q(P_frozen; S_displaced) is what the
            // Jet holds fixed, not the displaced SCF density.
            shifted.electronic_state.density = Some(density.clone());
            let state = &shifted.electronic_state;
            apply_triplet_kernel(state, &shifted.scc_potential, &d_sym).expect("K^T")
        };
        let frozen_g_at = |coordinate: usize, step: f64| -> crate::matrix::Matrix {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += step;
            let moved = crate::molecule::Molecule::new(atoms, 0).expect("displaced");
            let mut shifted = calculator
                .generate_scf_state(&moved, options.clone())
                .expect("displaced SCF");
            shifted.electronic_state.density = Some(density.clone());
            let state = &shifted.electronic_state;
            triplet_g_matrix(state, &shifted.scc_potential, &options, &d_sym).expect("g^T")
        };
        for (analytic, frozen_at, what) in [
            (
                &analytic_k,
                &frozen_kernel_at as &dyn Fn(usize, f64) -> crate::matrix::Matrix,
                "K^T,(b)",
            ),
            (
                &analytic_g,
                &frozen_g_at as &dyn Fn(usize, f64) -> crate::matrix::Matrix,
                "g^T,(b)",
            ),
        ] {
            let central = |h: f64| -> crate::matrix::Matrix {
                let mut plus = frozen_at(b, h);
                plus.add_scaled_assign(&frozen_at(b, -h), -1.0)
                    .expect("diff");
                plus.scaled(1.0 / (2.0 * h))
            };
            let h = 1.0e-3;
            let fd_2h = central(2.0 * h);
            let fd_h = central(h);
            let fd_half = central(0.5 * h);
            let mut err_2h = 0.0_f64;
            let mut err_h = 0.0_f64;
            let mut err_r = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    let rich = (4.0 * fd_half[(i, j)] - fd_h[(i, j)]) / 3.0;
                    err_2h = err_2h.max((fd_2h[(i, j)] - analytic[(i, j)]).abs());
                    err_h = err_h.max((fd_h[(i, j)] - analytic[(i, j)]).abs());
                    err_r = err_r.max((rich - analytic[(i, j)]).abs());
                }
            }
            let scale = analytic.max_abs().max(1.0e-300);
            let ratio = err_2h / err_h.max(1.0e-300);
            let rel = err_r / scale;
            eprintln!(
                "the excited-state Hessian triplet spike {what} (coord {b}): scale {scale:.3e}, FD err 2h/h/Rich \
                 {err_2h:.3e}/{err_h:.3e}/{err_r:.3e} (rel {rel:.3e}, ratio {ratio:.3})"
            );
            if err_h > 1.0e-8 * scale {
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "{what}: Richardson ratio {ratio:.3} outside [3.5,4.5]"
                );
            }
            assert!(
                rel <= 1.0e-8,
                "{what}: vs Richardson FD rel {rel:.3e} > 1e-8 (err {err_r:.3e} on {scale:.3e})"
            );
        }
        // Symmetry, asserted never imposed.
        let mut asym_k = 0.0_f64;
        let mut asym_g = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                asym_k = asym_k.max((analytic_k[(i, j)] - analytic_k[(j, i)]).abs());
                asym_g = asym_g.max((analytic_g[(i, j)] - analytic_g[(j, i)]).abs());
            }
        }
        eprintln!(
            "the excited-state Hessian triplet spike symmetry: K {asym_k:.3e}, g {asym_g:.3e}"
        );
        assert!(asym_k <= 1.0e-12 * k_scale);
        assert!(asym_g <= 1.0e-12 * g_scale.max(1.0e-300));
    }
}
