// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The FROZEN second strain derivatives `E^{(εε)}_frozen` and `E^{(Rε)}_frozen`
//! of design §7 (strain response) — the last blocker of the analytic internal-strain
//! tensor `Λ` and the analytic clamped-ion elastic tensor `C` — and, on top of
//! them, the `2n+1` assemblies of both.
//!
//! # Route A, not a per-sector second derivative
//!
//! `E^{(ab)}_frozen = ∂²L/∂a∂b` at FIXED `(P, W)` is the explicit second
//! derivative of the Lagrangian `L = E[P; λ] − Tr[W (S(λ) − 1)]` (theory §1,
//! §5), i.e. `∂²E[P; λ]/∂a∂b − Tr[W ∂²S/∂a∂b]`. Every sector's energy at
//! fixed density is an explicit function of the geometry — positions, lattice
//! rows, image translations, the descriptor legs `CN`, `q_EEQ` and the q-vSZP
//! contraction coefficients, the Mulliken charges `q_sh = q_ref − Tr_sh(P S)`
//! and the AES moments `M = Tr(P · moment blocks)` — so design §1.4(b) Route A
//! applies verbatim: seed the geometry ONCE as an order-2 Jet
//! ([`crate::jet::builder::CartesianOverlapSeed::seed`], exact to order 2 in
//! every descriptor leg since parameter-direction frozen-Fock derivatives and mixed strain-displacement descriptor derivatives), evaluate the whole
//! frozen functional with Jet arithmetic, and read the second-order
//! coefficients. No sector needs a hand-written second derivative; each
//! needs its periodic ENERGY ASSEMBLY written over the seeded quantities,
//! which is what this module holds (the `Scalar`-generic kernels every sector
//! calls were genericized in the first Jet slice–the periodic and strain Jet seeds and the periodic Jet seed).
//!
//! The pure-strain block rides ONE `Jet<6, 2, 28>` seeded with the six Voigt
//! directions of the caller's [`StrainBasis`] (`CONV-VOIGT`); the mixed block
//! rides one `Jet<2, 2, 6>` per `(Cartesian dof, Voigt component)` pair —
//! [`crate::jet::builder::MAX_DIRECTIONS`] is 6, so a seven-direction seed is
//! not available, and the per-pair form costs the same coefficient work. A
//! mixed seed is `r = (1+ε)r⁰ + u` (the `jet::seed` module docs), i.e. the
//! [`MixedDerivativeFrame::PostStrainCartesian`] frame; the pre-strain affine
//! `Λ` of the Maxwell relation is reached through the registry rule
//! [`MixedDerivativeFrame::convert`] with the TOTAL analytic force, never by
//! re-seeding (theory §9).
//!
//! # Sectors (the same vocabulary as [`super::strain_response`]'s ledger)
//!
//! | sector | frozen energy over the seed | value / first-derivative gate |
//! |---|---|---|
//! | `h0` | `Tr[P H0(t)]`, the Jet builder's `MatrixKind::H0` fold | state `H0_Γ`; the band stress |
//! | `overlap.pulay` | `−Tr[W S(t)]` and the Mulliken chain `q_sh(t) = q_ref − Tr_sh(P S(t))` | `S_Γ`; the Pulay stress |
//! | `acp` | `Σ_p w_p (B(t) P B(t)ᵀ)_pp`, `MatrixKind::AcpProjectorOverlap` | `acp` energy term |
//! | `charge.second`, `charge.first_offsite` | `½ qᵀγ2(t)q`, the reference-offsite form; `γ2 = Γ_Ewald(t) + Σ_T [γ(r, η(CN(t))) − 1/r]` | `charge.second`, `charge.second_reference` |
//! | `charge.third_twobody`, `charge.third_onsite`, `charge.fourth` | `⅓Σγ3 q²(τ3(t)q)`, `Σγ3 q³/3`, `Σγ4 q⁴/24` | the same-named terms |
//! | `charge.first_onsite` | `Σ_s μ_s(CN(t))·switch(Q_A)·q_s` | `charge.first_onsite` |
//! | `charge.repulsion` | `½ z(Q(t))ᵀ M(r(t), α(CN(t))) z(Q(t))` | `charge.repulsion` / `repulsion` |
//! | `charge.d4` | the SCF pairwise `½ Σ_T dispmat(r)·c6(CN_d4, Q)` and the ATM triple sum | `charge.d4`, `dispersion` |
//! | `exchange.direct`, `exchange.vsh` | `½ Tr[P K_unified(S(t), γ̄(t), κ̄(t), λ(q(t)), ri(q(t)))]` | `unified_kfock` |
//! | `aes_mult`, `charge.aes` | `½ M(t)ᵀ T(t) M(t)`: the periodic Jet seed kernel exit at the base moments, its potentials against `δM(t)`, and the bilinear completion `½ δM₁ᵀ T₀ δM₁` | `aes` |
//! | `h0_anisotropy` | `Tr[P H_aniso(t)]`, the periodic Γ fold over Jet moment blocks and Jet pair fields | state `h0_anisotropy` |
//!
//! Every image set, screen and cutoff decision is taken on the BASE `f64`
//! geometry and then held fixed (design §1.4(e)/(f)), exactly as the analytic
//! stress differentiates the same sums; the Ewald splitting parameter and its
//! image/G sets are fixed too (the tolerance-converged energy is α-independent).
//! The `S` this module evaluates is the production METRIC, i.e. the raw fold
//! plus `GeneratedScfOptions::overlap_diagonal_shift·I`
//! (`FrozenContext::overlap_shift`): that constant is what every production
//! energy reading `S` — the Mulliken chain, the Pulay term, the unified
//! exchange kernel — was evaluated with, and being constant it changes no
//! derivative of any order.
//!
//! ## What "fixed at the base point" costs a FINITE-DIFFERENCE reference
//!
//! A gate that re-seeds the functional at a PROBE geometry gets a probe whose
//! sets were decided at ITS OWN base point, so the mapping
//! `probe geometry ↦ frozen energy` is only piecewise smooth: it jumps by
//! whatever the crossed screen was worth. MEASURED on the distorted-NaCl gate
//! below, differencing the `h0` sector's strain gradient over probes at
//! `a = ±k·2.5e-4`: the odd part of `g_0(a)` departs from the cubic through
//! its `k = 1` and `k = 4` samples by `+2.3e-9` at `k = 2` and `+6.7e-10` at
//! `k = 3` — a `~2e-9` Eh non-smoothness floor on a `2.4e-1` gradient, which
//! puts a `~2e-9/2h` floor under any central difference of it and shows up as
//! an erratic, non-power-law component in a convergence table. It is the
//! convention, not a defect; the `acp` sector, whose projector image set is
//! decided by a plain distance screen, converges as a clean `O(h²)` (ratios
//! `4.00 / 9.00 / 16.00` over the same ladder).
//!
//! # Value guards (design §1.2 item 5 — reported for the kink audit)
//!
//! The bodies below are written over concrete `Jet<D, O, N>` values rather
//! than over a generic scalar bound, so `jet::kink_audit`'s signature scan does not pick them
//! up; the sites are listed here so the audit's owner can register them. Every
//! one is a NUMERICAL GUARD or a PHYSICAL IMAGE TRUNCATION evaluated on the
//! Jet's value, mirroring the production `f64` guard of the loop it copies:
//!
//! * `r.value() <= 1e-12 || r.value() > cutoff` in the γ2 / τ3 short-range,
//!   D4 CN and H0-anisotropy field image loops (production: the same guards
//!   in `build_charge_gamma2_periodic`, `build_charge_tau3`,
//!   `periodic_coordination_sum`, `build_h0_anisotropy_atom_fields`) —
//!   lower bound numerical (zero derivative), upper bound the C⁰ image
//!   truncation every gate fixture keeps a margin from;
//! * `r.value() <= 1e-14 || r.value() > cutoff` in the repulsion and D4
//!   pairwise image loops (`repulsion_matrix_images`,
//!   `d4srev_pairwise_scf_energy_potential_images`);
//! * `r2.value() <= 1e-28 || r2.value() > cutoff²` in the ATM neighbour
//!   list and the `k == j && t3 == t2` vertex exclusion
//!   (`d4_xtb_atm_energy_gradient_images`);
//! * `wi.value().abs() * wj.value().abs() < GWCUT` — the D4 reference-pair
//!   weight screen (`GWCUT = 1e-7`, a numerical guard on a term that is
//!   below 1e-7 of the pair nuclear frozen-Fock derivatives when skipped);
//! * `c6.value() == 0.0` — the ATM zero-nuclear frozen-Fock derivatives skip (an exact-zero test on a
//!   value that is identically zero when it fires);
//! * `sum.value() <= 1e-12` — the τ3 degenerate-hardness guard;
//! * `r.value() == 0.0` in the MFX offsite kernel (`mfx_offsite_gamma`'s own
//!   guard, constant branch);
//! * `d.value()` in `first_order_switch`, `d4_screened_inverse_radius`,
//!   `alpha_pair`, `d4srev_pairwise_reference_weight_values`, `softmin_images`
//!   are the already-audited sites of the kernels this module calls.
//!
//! Model kinks the fixtures must keep a margin from: the repulsion
//! `cn.max(0)` (C⁰) and every image truncation above.

use crate::calculator::GxtbCalculator;
use crate::elastic::ElasticConstants;
use crate::elastic::internal_strain::{
    InternalStrain, InternalStrainOptions, InternalStrainRoute, RelaxedIonElastic,
};
use crate::error::{GxtbError, Result};
use crate::formula::fock::{fx_d_probe_scales, sameshell_ri_factor};
use crate::formula::overlap::{ShellFunctions, moment_blocks_shells};
use crate::formula::repulsion::{alpha_pair, pair_kernel_value};
use crate::formula::thirdorder::{TAU3_OFFSITE_DECAY, TAU3_OFFSITE_PREF, TAU3_ONSITE_COEFF};
use crate::formula::{
    AesAtomicMultipolePotential, AesAtomicMultipoles, D4ElementReferenceTable, D4SRevParameters,
    RepulsionElement, RepulsionPair, d4_dynamic_polarizability_integral, e_fourth,
    first_order_switch, gbocorr_kernel, gbocorr_pair_prefactor, gbocorr_pair_radius,
    gxtb_effective_coulomb_eta, gxtb_effective_coulomb_gamma, mfx_shell_weight,
    repulsion_scaled_alpha, repulsion_scaled_zeff,
};
use crate::integrals::{
    AES_MOMENT_POWERS, AES_QUAD_ROWCOL, AES_SCREEN_LN_TOL, GeneratedSccPotential,
    GeneratedScfOptions, GeneratedScfState, H0_ANISOTROPY_FIELD_CUTOFF, H0_ANISOTROPY_IMAGE_CUTOFF,
    ShellBasis, build_aes_multipole_parameters, build_h0_anisotropy_pair_parameters,
    charge_second_order_hardness_inputs, charge_shell_active, gxtb_periodic_ewald_tolerance,
    gxtb_periodic_gamma_sr_cutoff, required_positive_parameter, required_shell_hardness,
    shell_pair_overlap_negligible,
};
use crate::jet::builder::{
    CartesianOverlapSeed, JetDirections, MatrixKind, SeededGeometry, aes_interactions,
    constant_exponents, spherical_block,
};
use crate::jet::seed::Direction;
use crate::jet::static_blocks::{STATIC_MOMENT_POWERS, is_static_center};
use crate::jet::{Jet, Scalar};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::ewald::ReciprocalPhase;
use crate::periodic::lattice::{det, reciprocal, softmin_images_masked};
use crate::periodic::{
    EwaldSummation, Lattice, LatticeImage, lattice_translations_within, pair_margin,
};
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::response::strain_frame::{MixedDerivativeFrame, StrainBasis, VOIGT_PAIRS};
use crate::response::strain_response::{
    StrainDensityResponse, frozen_strain_second_ledger, strain_density_response_for_state,
    voigt_strain_direction,
};

pub(crate) mod path_hessian;

/// The pure-strain Jet: six Voigt directions, order 2.
pub type StrainJet = Jet<6, 2, 28>;
/// The mixed Jet: one Cartesian direction and one Voigt direction, order 2.
pub type MixedJet = Jet<2, 2, 6>;

/// A dense Jet-valued matrix (row-major nested vectors).
pub(crate) type JetMat<J> = Vec<Vec<J>>;

// ---------------------------------------------------------------------------
// Small Jet-matrix helpers
// ---------------------------------------------------------------------------

fn jet_zeros<const D: usize, const O: usize, const N: usize>(
    rows: usize,
    cols: usize,
) -> JetMat<Jet<D, O, N>> {
    vec![vec![Jet::<D, O, N>::constant(0.0); cols]; rows]
}

/// `a · b` with both factors Jet-valued.
fn jet_mul_jet<const D: usize, const O: usize, const N: usize>(
    a: &JetMat<Jet<D, O, N>>,
    b: &JetMat<Jet<D, O, N>>,
) -> JetMat<Jet<D, O, N>> {
    let cols = b.first().map_or(0, Vec::len);
    let inner = b.len();
    let mut out = jet_zeros::<D, O, N>(a.len(), cols);
    for (a_row, out_row) in a.iter().zip(out.iter_mut()) {
        for (k, &aik) in a_row.iter().enumerate().take(inner) {
            for (slot, &bkj) in out_row.iter_mut().zip(b[k].iter()) {
                *slot += aik * bkj;
            }
        }
    }
    out
}

/// `Σ_ij w_ij x_ij(t)` — the trace product of an `f64` weight with a Jet
/// matrix, in `Matrix::trace_product`'s row-major order.
/// `Σ_ij a_ij b_ij` for two Jet matrices (the density-Jet trace).
fn jet_trace_jets<const D: usize, const O: usize, const N: usize>(
    a: &JetMat<Jet<D, O, N>>,
    b: &JetMat<Jet<D, O, N>>,
) -> Jet<D, O, N> {
    let mut sum = Jet::<D, O, N>::constant(0.0);
    for (a_row, b_row) in a.iter().zip(b.iter()) {
        for (x, y) in a_row.iter().zip(b_row.iter()) {
            sum += *x * *y;
        }
    }
    sum
}

/// The constant Jet matrix of an `f64` matrix.
fn jet_constant_matrix<const D: usize, const O: usize, const N: usize>(
    m: &Matrix,
) -> JetMat<Jet<D, O, N>> {
    (0..m.nrows())
        .map(|i| {
            (0..m.ncols())
                .map(|j| Jet::<D, O, N>::constant(m[(i, j)]))
                .collect()
        })
        .collect()
}

fn jet_trace_product<const D: usize, const O: usize, const N: usize>(
    weight: &Matrix,
    x: &JetMat<Jet<D, O, N>>,
) -> Jet<D, O, N> {
    let mut sum = Jet::<D, O, N>::constant(0.0);
    for (i, row) in x.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            sum += *value * weight[(i, j)];
        }
    }
    sum
}

/// `|v|` of a Jet 3-vector.
fn jet_norm<const D: usize, const O: usize, const N: usize>(v: &[Jet<D, O, N>; 3]) -> Jet<D, O, N> {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// The slot of a `Jet<D, O, N>` that receives each coefficient of a
/// `Jet<GD, GO, GN>` carried on its first `GD` variables.
struct Promotion<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>;

impl<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
> Promotion<GD, GO, GN, D, O, N>
{
    const SLOTS: [usize; GN] = {
        assert!(GD <= D && GO <= O, "a promotion never drops a coefficient");
        let mut slots = [0; GN];
        let mut k = 0;
        while k < GN {
            let mut alpha = [0u8; D];
            let mut d = 0;
            while d < GD {
                alpha[d] = Jet::<GD, GO, GN>::MULTI_INDEX[k][d];
                d += 1;
            }
            slots[k] = match Jet::<D, O, N>::index_of(&alpha) {
                Some(slot) => slot,
                None => panic!("every promoted multi-index exists in the larger Jet"),
            };
            k += 1;
        }
        slots
    };
}

/// `x` on the first `GD` variables of a larger Jet. The result carries the
/// geometry orders `x` carries, `GO`: a slot of higher geometry order reads
/// the product of lower-order factors only and is not a derivative.
fn promote<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    x: &Jet<GD, GO, GN>,
) -> Jet<D, O, N> {
    let mut coefficients = [0.0; N];
    for (&slot, &value) in Promotion::<GD, GO, GN, D, O, N>::SLOTS
        .iter()
        .zip(x.taylor_coefficients())
    {
        coefficients[slot] = value;
    }
    Jet::<D, O, N>::from_taylor(coefficients)
}

fn promote_matrix<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    m: &JetMat<Jet<GD, GO, GN>>,
) -> JetMat<Jet<D, O, N>> {
    m.iter()
        .map(|row| row.iter().map(promote).collect())
        .collect()
}

/// The image translation `n·A(t)` of a seeded geometry.
fn translation_of<const D: usize, const O: usize, const N: usize>(
    geometry: &SeededGeometry<Jet<D, O, N>>,
    image: &LatticeImage,
) -> Result<[Jet<D, O, N>; 3]> {
    geometry.translation(image.n)
}

// ---------------------------------------------------------------------------
// The inputs gathered ONCE from the converged state
// ---------------------------------------------------------------------------

/// The frozen inputs of the charge family (the design notes registry sectors
/// `charge.*` except repulsion / D4 / AES).
pub(crate) struct ChargeInputs {
    /// Per shell: the CN-independent shell hardness `U_s` (0 for an inactive
    /// shell) and the `pa_tb2_hubbard_cn` scale, so that
    /// `η_s(CN) = gxtb_effective_coulomb_eta(U_s, k_s, CN)`.
    hardness_base: Vec<f64>,
    hubbard_cn_scale: Vec<f64>,
    active: Vec<bool>,
    gexp: f64,
    sr_cutoff: f64,
    gamma_images: Vec<LatticeImage>,
    /// `None` on a molecule: the effective-Coulomb kernel on the direct
    /// distance, no long range, no `−1/r` short-range difference.
    ewald: Option<EwaldSummation>,
    include_second: bool,
    include_reference: bool,
    include_first_offsite: bool,
    include_third_twobody: bool,
    delta_reference: Vec<f64>,
    gamma3: Vec<f64>,
    /// `Some` when the third-order onsite term is on.
    third_onsite: bool,
    gamma4: Option<Vec<f64>>,
    /// Per shell `(ps_tb1_ipea, pa_tb1_ipea_cn)` of the first-order onsite
    /// chemical potential `μ_s(CN)`; `None` when the term is off.
    ipea: Option<Vec<(f64, f64)>>,
    ipea_legacy: bool,
    switch: (f64, f64, f64),
}

pub(crate) struct RepulsionInputs {
    pub(crate) elements: Vec<RepulsionElement>,
    pub(crate) pair: RepulsionPair,
    pub(crate) cutoff: f64,
    pub(crate) images: Vec<LatticeImage>,
}

pub(crate) struct D4Inputs {
    pub(crate) params: D4SRevParameters,
    pub(crate) atomic_numbers: Vec<u8>,
    rcov: Vec<f64>,
    denominator_exponent: f64,
    cn_cutoff: f64,
    cn_images: Vec<LatticeImage>,
    /// SCF pairwise piece: the per-atom reference tables, the per-pair
    /// `rdamp`, and `ref_c6[iat][jat][iref][jref]` (geometry-independent).
    pub(crate) scf_tables: Vec<D4ElementReferenceTable>,
    pub(crate) scf_ref_c6: Vec<Vec<Vec<Vec<f64>>>>,
    pub(crate) scf_cutoff: f64,
    pub(crate) scf_images: Vec<LatticeImage>,
    /// ATM piece: its (possibly different) reference tables and `ref_c6`,
    /// the element-constant `r4r2`, the triple cutoff and its images.
    atm_tables: Vec<D4ElementReferenceTable>,
    atm_ref_c6: Vec<Vec<Vec<Vec<f64>>>>,
    r4r2: Vec<f64>,
    atm_cutoff: f64,
    atm_images: Vec<LatticeImage>,
}

pub(crate) struct ExchangeInputs {
    /// Per shell: the exchange hardness `U`, the offdiagonal-`l` scale and
    /// the averaging exponent.
    hardness: Vec<f64>,
    offdiag: Vec<f64>,
    avg_exp: Vec<f64>,
    /// Per offsite shell pair `(i < j, different atoms)`: `r0` (scaled vdW
    /// reference distance); same-atom pairs carry `None`.
    mfx_r0: Vec<Vec<Option<f64>>>,
    alpha: f64,
    omega: f64,
    k0: f64,
    k1: f64,
    c_diag: f64,
    zero_onsite: bool,
    tau_sq: f64,
    /// Per atom pair `(i < j)`: `(r0, reference_distance, coeff)` of the
    /// BOCORR kernel; `damping_scale` global.
    bocorr_pairs: Vec<Vec<(f64, f64, f64)>>,
    /// Per atom: the `pa_fock_cscale` table entry `c_A` the pair coefficient
    /// `coeff_AB = ½(c_A + c_B)` averages.
    ///
    /// Carried BESIDE the average because the NN parameter class
    /// `fock_cscale` shifts the per-atom entry, and the average alone cannot
    /// say which of its two contributors moved. The kernel is exactly linear
    /// in `coeff`, so this is all the seed needs.
    bocorr_atom_scale: Vec<f64>,
    damping_scale: f64,
    /// Shell-reduced OFX base coupling and per-shell `kq`.
    base_lambda: Matrix,
    kq_shell: Vec<f64>,
    shell_l: Vec<usize>,
    ao_atom: Vec<usize>,
    /// The diagnostic probe scales (all `1.0` in production).
    atom_scale: f64,
    symv_d_scale: f64,
    fx_scales: (f64, f64),
}

struct AesInputs {
    /// The converged multipoles: fixed damping / radii / pair radii and the
    /// base moments `M₀`.
    base: AesAtomicMultipoles,
    dipole_scales: Vec<f64>,
    moment_cutoff: f64,
    moment_images: Vec<LatticeImage>,
    moment_dip_scale_flag: bool,
}

pub(crate) struct AnisoInputs {
    dipole_scales: Matrix,
    reference_distances: Matrix,
    alpha: f64,
    /// The field pair cutoff (the periodic constant, or ∞ on a molecule).
    field_cutoff: f64,
    field_images: Vec<LatticeImage>,
    pair_images: Vec<LatticeImage>,
}

struct AcpInputs {
    weights: Option<Vec<f64>>,
}

/// Everything the frozen functional reads besides the seeded geometry.
pub(crate) struct FrozenContext<'a> {
    solvation: Option<crate::solvation::SolvationRequest>,
    /// `None` for a molecule (the generic frozen-energy engine): every image list is then the single
    /// home translation and the Ewald long range is absent.
    pub(crate) cell: Option<&'a Lattice>,
    potential: &'a GeneratedSccPotential,
    density: &'a Matrix,
    weighted: Matrix,
    seed: CartesianOverlapSeed,
    /// `GeneratedScfOptions::overlap_diagonal_shift` — the numerical
    /// regularizer `integrals::cycle_build` adds to the RAW overlap diagonal
    /// before the generalized eigenproblem, and therefore the metric every
    /// production energy that reads `S` was evaluated with. Carried here so
    /// the frozen functional evaluates the SAME `S`; being a constant it
    /// enters no derivative of any order.
    overlap_shift: f64,
    /// The converged uniform external field (a.u.), `[0; 3]` without one:
    /// the base the seed's field legs add to in the `external_field` sector
    /// (`E = −F·μ(P; R)`, the production term). Molecular only — under PBC
    /// the field is a d/dk perturbation and the context refuses it.
    base_field: [f64; 3],
    /// Open-shell reference (the open-shell frozen-kernel engine): the converged per-spin densities and
    /// the shell spin-coupling table; `None` for a closed shell. Every
    /// sector but two reads the TOTAL density; the exchange sector is
    /// `2 Σ_σ E^R[P^σ]` with the λ kernels of the total shell charges (the
    /// production `energy_and_focks`), and the spin sector `½ mᵀ W m` on the
    /// shell magnetization `m = pop(P^α) − pop(P^β)`.
    spin: Option<SpinInputs>,
    nat: usize,
    nao: usize,
    pub(crate) charge: Option<ChargeInputs>,
    pub(crate) repulsion: Option<RepulsionInputs>,
    pub(crate) d4: Option<D4Inputs>,
    pub(crate) exchange: Option<ExchangeInputs>,
    aes: Option<AesInputs>,
    aniso: Option<AnisoInputs>,
    acp: Option<AcpInputs>,
}

/// The open-shell inputs of the frozen functional (the open-shell frozen-kernel engine).
struct SpinInputs {
    alpha: Matrix,
    beta: Matrix,
    /// `W_{ll'}` (nshell × nshell, row-major); `None` when the spin term is
    /// inactive.
    coupling: Option<Vec<f64>>,
    /// Per atom, `1/scale_A` — the factor that turns the coupling into its
    /// own `spin_scale` derivative, because `W_{ll'} = base_{ll'}·scale_A` on
    /// same-atom shell pairs makes `∂W/∂scale_A = W/scale_A`. Zero where
    /// either the baseline or the shifted scale is zero, matching
    /// `nn::adjoint_analytic`'s short-circuit (the coupling is genuinely
    /// inert there, so the derivative is too).
    scale_derivative: Vec<f64>,
}

/// `1/scale_A` per atom for the `spin_scale` Jet seed; see
/// [`SpinInputs::scale_derivative`].
pub(crate) fn spin_scale_derivative(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Vec<f64>> {
    let store = calculator.parameters();
    let gxtb = store.gxtb();
    let numbers = molecule.atomic_numbers();
    let mut out = Vec::with_capacity(numbers.len());
    for (atom, &z) in numbers.iter().enumerate() {
        let baseline = gxtb.spin_scale(z)?;
        let shifted = match options.nn_shifts.as_ref() {
            Some(shifts) => store
                .gxtb_with_shifts(crate::nn::ShiftView::new(shifts))
                .spin_scale_for_atom(z, atom)?,
            None => baseline,
        };
        out.push(if baseline == 0.0 || shifted == 0.0 {
            0.0
        } else {
            1.0 / shifted
        });
    }
    Ok(out)
}

/// One sector's Jet energy, by the ledger name.
#[derive(Clone, Debug)]
pub(crate) struct SectorEnergy<J> {
    pub name: &'static str,
    pub energy: J,
}

/// The frozen functional evaluated on one seed: per-sector Jets and their
/// sum (the Pulay `−Tr[W S]` is its own sector, `overlap.pulay`).
#[derive(Clone, Debug)]
pub(crate) struct FrozenEnergy<J> {
    pub sectors: Vec<SectorEnergy<J>>,
    pub total: J,
}

fn invalid(message: String) -> GxtbError {
    GxtbError::InvalidInput(message)
}

/// The single home translation a molecule's pair loops run over.
fn home_image() -> LatticeImage {
    LatticeImage {
        n: [0, 0, 0],
        translation: [0.0; 3],
    }
}

/// The production image list of a cell within `cutoff` (with the caller's
/// margin), or the single home image for a molecule.
fn images_or_home(
    cell: Option<&Lattice>,
    cutoff: f64,
    margin: impl FnOnce(&Lattice) -> f64,
) -> Result<Vec<LatticeImage>> {
    match cell {
        Some(cell) => lattice_translations_within(cell, cutoff, margin(cell)),
        None => Ok(vec![home_image()]),
    }
}

/// The field the `external_field` sector sees: the seed's field legs on top
/// of the converged base field; `None` when both are zero (the sector is
/// then absent, as the production term is).
fn external_field_jet<const D: usize, const O: usize, const N: usize>(
    geometry: &SeededGeometry<Jet<D, O, N>>,
    base: [f64; 3],
) -> Option<[Jet<D, O, N>; 3]> {
    let base_live = base.iter().any(|v| *v != 0.0);
    let constant = |axis: usize| Jet::<D, O, N>::constant(base[axis]);
    match (&geometry.field, base_live) {
        (None, false) => None,
        (None, true) => Some([constant(0), constant(1), constant(2)]),
        (Some(f), _) => Some([f[0] + constant(0), f[1] + constant(1), f[2] + constant(2)]),
    }
}

fn sector_not_implemented(sector: &str, why: &str, stage: &str) -> GxtbError {
    GxtbError::NotImplemented {
        feature: format!(
            "the frozen second strain derivative of the {sector} sector: {why}. A partial \
             E^(εε)_frozen produces an elastic tensor that passes every symmetry gate and is \
             wrong, so the assembly refuses instead of dropping the sector"
        ),
        stage: stage.to_string(),
    }
}

/// The H0-anisotropy inputs of a state (the pair parameters, the field and
/// pair image sets) — `None` when the term is off. Shared by the frozen
/// functional and the frozen-kernel Jet (the frozen Fock Hessian Jet).
pub(crate) fn gather_aniso_inputs(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &crate::calculator::ElectronicState,
    view: &crate::parameters::GxtbParameterView<'_>,
    cell: Option<&Lattice>,
    positions: &[[f64; 3]],
    shells: &[crate::integrals::ShellBasis],
) -> Result<Option<AnisoInputs>> {
    if !(options.include_h0_anisotropy && state.h0_anisotropy.is_some()) {
        return Ok(None);
    }
    let pair_parameters = build_h0_anisotropy_pair_parameters(molecule, view)?;
    let field_images = images_or_home(cell, H0_ANISOTROPY_FIELD_CUTOFF, |c| {
        crate::periodic::neighbors::pair_margin_positions(c, positions)
    })?;
    let centers: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
    let pair_images = images_or_home(cell, H0_ANISOTROPY_IMAGE_CUTOFF, |c| {
        crate::periodic::neighbors::pair_margin_positions(c, &centers)
    })?;
    Ok(Some(AnisoInputs {
        dipole_scales: pair_parameters.dipole_scales,
        reference_distances: pair_parameters.reference_distances,
        alpha: pair_parameters.alpha,
        // The molecular production field loop has no cutoff.
        field_cutoff: if cell.is_some() {
            H0_ANISOTROPY_FIELD_CUTOFF
        } else {
            f64::INFINITY
        },
        field_images,
        pair_images,
    }))
}

impl<'a> FrozenContext<'a> {
    /// Gather the frozen inputs of a converged closed-shell periodic state
    /// (derivative buffers on).
    ///
    /// # Errors
    /// A molecule without a cell; the iterated-basis configuration; an
    /// open-shell state; an active external-field / solvation / non-unified
    /// exchange sector (typed refusals naming their stage, the same set
    /// `strain_fock_derivatives` refuses); a diagnostic configuration whose
    /// energy is not the production functional (the masked second-order
    /// forms, the legacy Hubbard-CN probe, NN parameter shifts).
    pub(crate) fn gather(
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        options: &'a GeneratedScfOptions,
        generated: &'a GeneratedScfState,
        density: &'a Matrix,
    ) -> Result<Self> {
        let weighted =
            crate::hessian::hessian_energy_weighted_density(&generated.electronic_state)?
                .ok_or_else(|| {
                    invalid("the frozen functional needs the energy-weighted density".to_string())
                })?;
        Self::gather_with_weighted(calculator, molecule, options, generated, density, weighted)
    }

    /// [`Self::gather`] with the energy-weighted density supplied by the
    /// caller: the frozen functional at `molecule`'s geometry (its own
    /// tables, shells and image sets) but at a FIXED `(P, W)` — what a
    /// finite-difference reference of the frozen derivatives needs
    /// (design §1.6(e): the difference of two frozen objects at displaced
    /// geometries with the reference density held).
    pub(crate) fn gather_with_weighted(
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        options: &'a GeneratedScfOptions,
        generated: &'a GeneratedScfState,
        density: &'a Matrix,
        weighted: Matrix,
    ) -> Result<Self> {
        crate::nn::path::require_fitted(options, molecule)?;
        // The generic frozen-energy engine: a molecule is a first-class input (home image only, no Ewald).
        let cell = molecule.cell();
        if options.iterate_qvszp_basis_charges {
            return Err(invalid(
                "the frozen strain second derivative assumes the cold EEQ-BC q-vSZP basis \
                 (iterate_qvszp_basis_charges = false)"
                    .to_string(),
            ));
        }
        // NN shifts (the parameter-direction Jet seed step 2): every parameter the sectors read below comes
        // from the SHIFTED view, the general CN from the shifted radii, and
        // the seed's descriptors and shells follow the installed model since
        // The parameter-direction Jet seed step 3 — so the functional is the production one under `--nn`
        // and the parameter adjoint differentiates at the shifted point.
        let potential = &generated.scc_potential;
        let state = &generated.electronic_state;
        // The open-shell frozen-kernel engine: an open-shell reference carries its per-spin densities; the
        // caller's `density` must be their SUM (every total-density sector
        // reads it as the production restricted assembly does).
        let spin = match (&state.alpha_density, &state.beta_density) {
            (Some(alpha), Some(beta)) => {
                let mut total = alpha.clone();
                total.add_assign(beta)?;
                let mut defect = 0.0_f64;
                for i in 0..total.nrows() {
                    for j in 0..total.ncols() {
                        defect = defect.max((total[(i, j)] - density[(i, j)]).abs());
                    }
                }
                if !(defect <= 1.0e-12 * density.max_abs().max(1.0)) {
                    return Err(invalid(format!(
                        "the frozen functional of an open-shell state takes the TOTAL density \
                         (α + β); the supplied density differs from it by {defect:.3e}"
                    )));
                }
                Some(SpinInputs {
                    alpha: alpha.clone(),
                    beta: beta.clone(),
                    coupling: potential.spin_coupling.clone(),
                    scale_derivative: spin_scale_derivative(calculator, molecule, options)?,
                })
            }
            (None, None) => None,
            _ => {
                return Err(invalid(
                    "an open-shell state with only one spin density".to_string(),
                ));
            }
        };
        // The uniform field is a molecular sector (`E = −F·μ(P; R)`, the
        // production `external_field` term); under PBC it is a d/dk
        // perturbation and the −F·R_A channel is not defined.
        let base_field = match (potential.electric_field, cell) {
            (Some(_), Some(_)) => {
                return Err(sector_not_implemented(
                    "external field",
                    "the uniform field under PBC is a d/dk perturbation whose strain response is \
                     not defined through the molecular −F·R_A channel",
                    "the periodic electric-field response (design §6)",
                ));
            }
            (Some(field), None) => field,
            (None, _) => [0.0; 3],
        };
        // Molecular post-SCF CPCM-X is the one solvated configuration this
        // functional carries (its SCF holds the conductor core alone, added as
        // the `solvation.alpb` sector below); everything else keeps the typed
        // refusal.
        if (options.solvation.is_some() || potential.solvation_state.is_some())
            && !(cell.is_none()
                && crate::solvation::quadratic_jet::supported(options.solvation.as_ref()))
        {
            return Err(sector_not_implemented(
                "ALPB solvation",
                "the solvation operator's strain response (Born radii, SASA, shape descriptor) \
                 is not derived",
                "the generic solvation value paths (design §1.3)",
            ));
        }
        if potential.mfx_gamma.is_some()
            && (potential.ofx_lambda.is_none()
                || potential.ofx_kq.is_none()
                || potential.mfx_bocorr.is_none())
        {
            return Err(sector_not_implemented(
                "non-unified exchange (standalone MFX or MFX+BOCORR without OFX)",
                "only the UNIFIED kfock pipeline's energy is assembled over the seed",
                "strain response (design §7): non-unified exchange E^(εε)_frozen",
            ));
        }
        if potential.mfx_post_scale.is_some() {
            return Err(invalid(
                "the frozen strain second derivative does not carry the MFX post-scale \
                 diagnostic"
                    .to_string(),
            ));
        }
        if crate::diagnostics::env_flag("DIAG_SPLIT_KFOCK") {
            return Err(invalid(
                "DIAG_SPLIT_KFOCK selects the split exchange path, whose energy is not the \
                 unified functional assembled here"
                    .to_string(),
            ));
        }
        if weighted.nrows() != density.nrows() || weighted.ncols() != density.ncols() {
            return Err(invalid(format!(
                "the frozen functional's energy-weighted density is {}x{} for a {}x{} density",
                weighted.nrows(),
                weighted.ncols(),
                density.nrows(),
                density.ncols()
            )));
        }
        let seed = CartesianOverlapSeed::build(&calculator.parameters, molecule, options)?;
        let nat = molecule.len();
        let nao = density.nrows();
        if seed.shells().len() != potential.shells.len() {
            return Err(invalid(format!(
                "the Jet seed built {} shells, the converged potential has {}",
                seed.shells().len(),
                potential.shells.len()
            )));
        }
        let view = calculator
            .parameters
            .gxtb_with_shifts(options.nn_shift_view());
        let shells = &potential.shells;
        let cn_h0 = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            &calculator.parameters,
            molecule,
            options.nn_shift_view(),
        )?;
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();

        // --- Charge family ---------------------------------------------------
        let charge = {
            let any = potential.gamma2.is_some()
                || potential.first_order_mu.is_some()
                || potential.gamma3_shell.is_some()
                || potential.gamma4_shell.is_some();
            if !any {
                None
            } else {
                if potential.exclude_second_order_same_atom_pairs
                    || potential.exclude_second_order_diagonal_pairs
                {
                    return Err(invalid(
                        "the masked second-order charge forms (exclude_second_order_*) are \
                         diagnostics; the frozen strain functional assembles the production \
                         ½ qᵀγ2 q only"
                            .to_string(),
                    ));
                }
                if options.include_second_order_hubbard_cn_scaling {
                    return Err(invalid(
                        "include_second_order_hubbard_cn_scaling is the legacy CN-scaled \
                         hardness probe; the frozen strain functional carries the production \
                         effective-Coulomb η(CN) only"
                            .to_string(),
                    ));
                }
                if crate::diagnostics::env_value("DIAG_2ND_SCALE").is_some()
                    || crate::diagnostics::env_value("DIAG_SECOND_REFERENCE_SCALE").is_some()
                {
                    return Err(invalid(
                        "DIAG_2ND_SCALE / DIAG_SECOND_REFERENCE_SCALE rescale the charge energy; \
                         the frozen strain functional is the production one"
                            .to_string(),
                    ));
                }
                let (_, _, gexp) = charge_second_order_hardness_inputs(
                    &view,
                    shells,
                    &cn_h0.values,
                    options.include_second_order_hubbard_cn_scaling,
                )?;
                let mut hardness_base = Vec::with_capacity(shells.len());
                let mut hubbard_cn_scale = Vec::with_capacity(shells.len());
                let mut active = Vec::with_capacity(shells.len());
                for shell in shells.iter() {
                    let is_active = charge_shell_active(shell);
                    active.push(is_active);
                    if is_active {
                        hardness_base.push(required_shell_hardness(&view, shell, 0.0, false)?);
                        hubbard_cn_scale
                            .push(view.element_f64("pa_tb2_hubbard_cn", shell.atomic_number)?);
                    } else {
                        hardness_base.push(0.0);
                        hubbard_cn_scale.push(0.0);
                    }
                }
                // A molecule has no short-range cutoff (the production
                // `build_charge_gamma2` / `build_charge_tau3` molecular loops
                // run over every pair) and no Ewald long range.
                let sr_cutoff = if cell.is_some() {
                    gxtb_periodic_gamma_sr_cutoff()
                } else {
                    f64::INFINITY
                };
                let gamma_images =
                    images_or_home(cell, sr_cutoff, |c| pair_margin(c, molecule.atoms()))?;
                let ewald = match cell {
                    Some(cell) => Some(EwaldSummation::new(
                        cell,
                        nat,
                        gxtb_periodic_ewald_tolerance(),
                    )?),
                    None => None,
                };
                let ipea =
                    if potential.include_first_order_onsite && potential.first_order_mu.is_some() {
                        let mut table = Vec::with_capacity(shells.len());
                        for shell in shells.iter() {
                            table.push((
                                view.shell_ipea_raw(shell.atomic_number, shell.shell0)?,
                                view.element_f64("pa_tb1_ipea_cn", shell.atomic_number)?,
                            ));
                        }
                        Some(table)
                    } else {
                        None
                    };
                let switch = if ipea.is_some() {
                    crate::integrals::first_order_switch_values(
                        potential.first_order_kdis,
                        potential.first_order_kx,
                        potential.first_order_ks,
                    )?
                } else {
                    (0.0, 0.0, 0.0)
                };
                Some(ChargeInputs {
                    hardness_base,
                    hubbard_cn_scale,
                    active,
                    gexp,
                    sr_cutoff,
                    gamma_images,
                    ewald,
                    include_second: potential.gamma2.is_some(),
                    include_reference: potential.gamma2.is_some()
                        && potential.include_second_order_reference
                        && potential.first_order_delta_reference.is_some(),
                    include_first_offsite: potential.include_first_order_offsite
                        && potential.first_order_delta_reference.is_some()
                        && potential.gamma2.is_some(),
                    include_third_twobody: potential.gamma3_shell.is_some()
                        && potential.tau3.is_some(),
                    delta_reference: potential
                        .first_order_delta_reference
                        .clone()
                        .unwrap_or_default(),
                    gamma3: potential.gamma3_shell.clone().unwrap_or_default(),
                    third_onsite: potential.include_third_order_onsite
                        && potential.gamma3_shell.is_some(),
                    gamma4: potential.gamma4_shell.clone(),
                    ipea,
                    ipea_legacy: options.include_first_order_ipea_legacy_cn_scaling,
                    switch,
                })
            }
        };

        // --- Repulsion -------------------------------------------------------
        let repulsion = if calculator.options.include_repulsion {
            let mut elements = Vec::with_capacity(nat);
            for (atom_index, atom) in molecule.atoms().iter().enumerate() {
                elements.push(RepulsionElement::from_view(
                    &view,
                    atom.atomic_number,
                    atom_index,
                )?);
            }
            let pair = match calculator.options.repulsion_pair.as_ref() {
                Some(pair) => pair.clone(),
                None => RepulsionPair::from_store_required(&calculator.parameters)?,
            };
            let cutoff = calculator.options.repulsion_cutoff_bohr;
            let images = images_or_home(cell, cutoff, |c| pair_margin(c, molecule.atoms()))?;
            Some(RepulsionInputs {
                elements,
                pair,
                cutoff,
                images,
            })
        } else {
            None
        };

        // --- D4 --------------------------------------------------------------
        let d4 = match state.d4srev() {
            Some(bundle) if bundle.frequencies.is_some() && bundle.reference_tables.is_some() => {
                if bundle
                    .two_body_pairs
                    .as_ref()
                    .is_some_and(|p| !p.is_empty())
                    || bundle
                        .three_body_triples
                        .as_ref()
                        .is_some_and(|t| !t.is_empty())
                {
                    return Err(invalid(
                        "the frozen strain second derivative does not carry precomputed D4 \
                         pair/triple lists (synthetic-model path)"
                            .to_string(),
                    ));
                }
                if crate::diagnostics::value("DIAG_D4_POST_CN_MODE").is_some() {
                    return Err(invalid(
                        "DIAG_D4_POST_CN_MODE selects a study CN for the ATM term; the frozen \
                         strain functional carries the production plain erf CN"
                            .to_string(),
                    ));
                }
                let frequencies = bundle.frequencies.clone().expect("checked");
                let scf_tables_all = bundle.reference_tables.as_ref().expect("checked");
                let atm_tables_all = bundle
                    .dispersion_reference_tables
                    .as_ref()
                    .unwrap_or(scf_tables_all);
                let atomic_numbers = molecule.atomic_numbers();
                let find = |tables: &[D4ElementReferenceTable],
                            z: u8|
                 -> Result<D4ElementReferenceTable> {
                    tables
                        .iter()
                        .find(|table| table.atomic_number == z)
                        .cloned()
                        .ok_or_else(|| {
                            GxtbError::MissingParameter(format!("D4 reference table for Z={z}"))
                        })
                };
                let mut scf_tables = Vec::with_capacity(nat);
                let mut atm_tables = Vec::with_capacity(nat);
                for &z in &atomic_numbers {
                    scf_tables.push(find(scf_tables_all, z)?);
                    atm_tables.push(find(atm_tables_all, z)?);
                }
                let ref_c6 =
                    |tables: &[D4ElementReferenceTable]| -> Result<Vec<Vec<Vec<Vec<f64>>>>> {
                        let mut out = vec![vec![Vec::new(); nat]; nat];
                        for i in 0..nat {
                            for j in 0..nat {
                                let mut block = Vec::with_capacity(tables[i].states.len());
                                for state_i in &tables[i].states {
                                    let mut row = Vec::with_capacity(tables[j].states.len());
                                    for state_j in &tables[j].states {
                                        row.push(d4_dynamic_polarizability_integral(
                                            &frequencies,
                                            &state_i.polarizability,
                                            &state_j.polarizability,
                                        )?);
                                    }
                                    block.push(row);
                                }
                                out[i][j] = block;
                            }
                        }
                        Ok(out)
                    };
                let scf_ref_c6 = ref_c6(&scf_tables)?;
                let atm_ref_c6 = ref_c6(&atm_tables)?;
                let r4r2: Vec<f64> = atm_tables
                    .iter()
                    .map(|table| table.states.first().map(|s| s.r4r2).unwrap_or(0.0))
                    .collect();
                let mut rcov = Vec::with_capacity(nat);
                for &z in &atomic_numbers {
                    rcov.push(view.d4_erf_cov_radius(z)?);
                }
                let denominator_exponent = view.d4_erf_denominator_exponent()?;
                let cn_cutoff = 40.0;
                let cn_images =
                    images_or_home(cell, cn_cutoff, |c| pair_margin(c, molecule.atoms()))?;
                let scf_cutoff = crate::formula::dispersion_model::D4_SCF_PAIR_CUTOFF;
                let scf_images =
                    images_or_home(cell, scf_cutoff, |c| pair_margin(c, molecule.atoms()))?;
                let atm_cutoff = crate::diagnostics::parse_or(
                    "DIAG_D4_TRIPLE_CUTOFF_PBC",
                    crate::formula::dispersion_model::D4_ATM_TRIPLE_CUTOFF,
                );
                let atm_images =
                    images_or_home(cell, atm_cutoff, |c| pair_margin(c, molecule.atoms()))?;
                Some(D4Inputs {
                    params: bundle.parameters,
                    atomic_numbers,
                    rcov,
                    denominator_exponent,
                    cn_cutoff,
                    cn_images,
                    scf_tables,
                    scf_ref_c6,
                    scf_cutoff,
                    scf_images,
                    atm_tables,
                    atm_ref_c6,
                    r4r2,
                    atm_cutoff,
                    atm_images,
                })
            }
            _ => None,
        };

        // --- Unified exchange ------------------------------------------------
        let exchange = if let (Some(base_lambda_ao), Some(kq)) =
            (&state.ofx_lambda_base, &state.ofx_kq)
        {
            if potential.mfx_gamma.is_none() {
                None
            } else {
                let ao_shell = &potential.ao_shell;
                let nsh = shells.len();
                let mut rep = vec![usize::MAX; nsh];
                for (ao, &sh) in ao_shell.iter().enumerate() {
                    if rep[sh] == usize::MAX {
                        rep[sh] = ao;
                    }
                }
                let mut base_lambda = Matrix::zeros(nsh, nsh);
                for a in 0..nsh {
                    for b in 0..nsh {
                        base_lambda[(a, b)] = base_lambda_ao[(rep[a], rep[b])];
                    }
                }
                let kq_shell: Vec<f64> = rep.iter().map(|&ao| kq[ao]).collect();
                let u_scale: f64 = crate::diagnostics::env_parse_or("DIAG_MFX_U_SCALE", 1.0);
                let mut hardness = Vec::with_capacity(nsh);
                let mut offdiag = Vec::with_capacity(nsh);
                let mut avg_exp = Vec::with_capacity(nsh);
                for shell in shells.iter() {
                    let mut val = view.shell_hardness_exchange_for_atom(
                        shell.atomic_number,
                        shell.shell0,
                        shell.atom_index,
                    )?;
                    if val <= 1.0e-10 {
                        val =
                            view.hubbard_parameter_for_atom(shell.atomic_number, shell.atom_index)?;
                    }
                    let mut s = u_scale;
                    if shell.atomic_number == 92
                        && shell.angular_momentum == 3
                        && let Some(f) = crate::diagnostics::env_value("DIAG_MFX_UF_HARDNESS")
                            .and_then(|v| v.parse::<f64>().ok())
                    {
                        s *= f;
                    }
                    hardness.push(required_positive_parameter(
                        "ps_fock_shell_hubbard/pa_hubbard_parameter",
                        val * s,
                    )?);
                    offdiag.push(required_positive_parameter(
                        "pg_fock_offdiag_l",
                        view.offdiagonal_exchange_scaling(shell.angular_momentum)?,
                    )?);
                    avg_exp.push(required_positive_parameter(
                        "ps_fock_avg_exp",
                        view.exchange_averaging_exponent(shell.atomic_number, shell.shell0)?,
                    )?);
                }
                let globals = view.exchange_globals()?;
                let mut mfx_r0 = vec![vec![None; nsh]; nsh];
                for i in 0..nsh {
                    for j in (i + 1)..nsh {
                        if shells[i].atom_index != shells[j].atom_index {
                            mfx_r0[i][j] = Some(required_positive_parameter(
                                "hubbard_exp_r0 / scaled VDW pair radius",
                                view.mfx_hubbard_exp_reference_distance(
                                    shells[i].atomic_number,
                                    shells[j].atomic_number,
                                )?,
                            )?);
                        }
                    }
                }
                let damping_scale = required_positive_parameter(
                    "exchange_literal_5 / BOCORR damping scale",
                    globals.literal_5,
                )?;
                let mut bocorr_pairs = vec![vec![(0.0, 0.0, 0.0); nat]; nat];
                let mut bocorr_atom_scale = vec![0.0_f64; nat];
                for i in 0..nat {
                    let zi = molecule.atoms()[i].atomic_number;
                    let radius_i =
                        required_positive_parameter("pa_fock_crad", view.fock_crad(zi)?)?;
                    let scale_i = crate::integrals::required_finite_parameter(
                        "pa_fock_cscale",
                        view.fock_cscale_for_atom(zi, i)?,
                    )?;
                    bocorr_atom_scale[i] = scale_i;
                    for j in (i + 1)..nat {
                        let zj = molecule.atoms()[j].atomic_number;
                        let radius_j =
                            required_positive_parameter("pa_fock_crad", view.fock_crad(zj)?)?;
                        let scale_j = crate::integrals::required_finite_parameter(
                            "pa_fock_cscale",
                            view.fock_cscale_for_atom(zj, j)?,
                        )?;
                        let r0 = gbocorr_pair_radius(radius_i, radius_j);
                        let reference_distance = required_positive_parameter(
                            "vdW pair radius / BOCORR reference distance",
                            view.fock_vdw_pair_reference_distance(zi, zj)?,
                        )?;
                        let coeff = gbocorr_pair_prefactor(scale_i, scale_j, 1.0);
                        bocorr_pairs[i][j] = (r0, reference_distance, coeff);
                    }
                }
                let ao_atom: Vec<usize> = ao_shell
                    .iter()
                    .map(|&sh| potential.shell_atoms[sh])
                    .collect();
                let shell_l: Vec<usize> =
                    shells.iter().map(|shell| shell.angular_momentum).collect();
                Some(ExchangeInputs {
                    hardness,
                    offdiag,
                    avg_exp,
                    mfx_r0,
                    alpha: globals.alpha,
                    omega: globals.omega,
                    k0: globals.mfx_scalar_2,
                    k1: globals.literal_4,
                    c_diag: globals.mfx_scalar_1,
                    zero_onsite: crate::diagnostics::flag("DIAG_MFX_ZERO_ONSITE"),
                    tau_sq: crate::integrals::exchange_softmin_tau_sq(),
                    bocorr_pairs,
                    bocorr_atom_scale,
                    damping_scale,
                    base_lambda,
                    kq_shell,
                    shell_l,
                    ao_atom,
                    atom_scale: crate::diagnostics::env_parse_or("DIAG_KFOCK_ATOM_SCALE", 1.0),
                    symv_d_scale: crate::diagnostics::env_parse_or("DIAG_KFOCK_SYMV_D_SCALE", 1.0),
                    fx_scales: fx_d_probe_scales(),
                })
            }
        } else if potential.mfx_gamma.is_some() {
            return Err(sector_not_implemented(
                "non-unified exchange",
                "the state carries no OFX base coupling, so the unified kernel cannot be rebuilt",
                "strain response (design §7): non-unified exchange E^(εε)_frozen",
            ));
        } else {
            None
        };

        // --- AES -------------------------------------------------------------
        let aes = match &state.aes_atomic_multipoles {
            Some(multipoles) => {
                if crate::diagnostics::env_flag("AES_FOCK_FULL") {
                    // The energy is the `false` flavour either way; the flag
                    // only changes the Fock. Nothing to refuse.
                }
                let parameters = build_aes_multipole_parameters(molecule, &view)?;
                // The production moment image set (value cache, work items,
                // Jet fold): ONE owner of the cutoff and its env override.
                let moment_cutoff = crate::integrals::aes_moment_image_cutoff(shells);
                let centers: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
                let moment_images = images_or_home(cell, moment_cutoff, |c| {
                    crate::periodic::neighbors::pair_margin_positions(c, &centers)
                })?;
                Some(AesInputs {
                    base: multipoles.clone(),
                    dipole_scales: parameters.dipole_scales,
                    moment_cutoff,
                    moment_images,
                    moment_dip_scale_flag: crate::diagnostics::flag("DIAG_AES_MOMENT_DIPSCALE"),
                })
            }
            None => None,
        };

        // --- H0 anisotropy ---------------------------------------------------
        let aniso = gather_aniso_inputs(molecule, options, state, &view, cell, &positions, shells)?;

        // --- ACP -------------------------------------------------------------
        let acp = if state.acp_projector_overlap.is_some() {
            if state.acp_hamiltonian_adjoint.is_some() {
                return Err(invalid(
                    "the frozen strain second derivative does not carry an upstream ACP \
                     Hamiltonian adjoint (test-only wiring)"
                        .to_string(),
                ));
            }
            if crate::diagnostics::env_value("DIAG_ACP_SCALE").is_some() {
                return Err(invalid(
                    "DIAG_ACP_SCALE rescales the ACP Fock only".to_string(),
                ));
            }
            Some(AcpInputs {
                weights: state.acp_projector_weights.clone(),
            })
        } else {
            None
        };

        Ok(Self {
            solvation: options.solvation.clone(),
            cell,
            potential,
            density,
            weighted,
            seed,
            overlap_shift: options.overlap_diagonal_shift,
            base_field,
            spin,
            nat,
            nao,
            charge,
            repulsion,
            d4,
            exchange,
            aes,
            aniso,
            acp,
        })
    }

    /// The ledger names of the sectors this context will assemble.
    ///
    /// Owner: design §7 (strain response) (the analytic strain perturbation). It has NO caller
    /// on any target today -- not production, not a test -- because the sector
    /// ledger it feeds is the half of strain response that has not landed; it is kept so
    /// that track does not have to re-derive the sector list, and it is the one
    /// reason this exemption cannot be the self-policing `not(test)` form.
    #[allow(dead_code)]
    pub(crate) fn sector_names(&self) -> Vec<&'static str> {
        let mut names = vec!["h0", "overlap.pulay"];
        if self.acp.is_some() {
            names.push("acp");
        }
        if let Some(charge) = &self.charge {
            if charge.ipea.is_some() {
                names.push("charge.first_onsite");
            }
            if charge.include_first_offsite {
                names.push("charge.first_offsite");
            }
            if charge.include_second {
                names.push("charge.second");
            }
            if charge.third_onsite {
                names.push("charge.third_onsite");
            }
            if charge.include_third_twobody {
                names.push("charge.third_twobody");
            }
            if charge.gamma4.is_some() {
                names.push("charge.fourth");
            }
        }
        if self.repulsion.is_some() {
            names.push("charge.repulsion");
        }
        if self.d4.is_some() {
            names.push("charge.d4");
        }
        if self.exchange.is_some() {
            names.push("exchange.direct");
            names.push("exchange.vsh");
        }
        if self.aes.is_some() {
            names.push("aes_mult");
            names.push("charge.aes");
        }
        if self.aniso.is_some() {
            names.push("h0_anisotropy");
        }
        names
    }
}

// ---------------------------------------------------------------------------
// Builder-kind matrices: S(t), H0(t), B(t)
// ---------------------------------------------------------------------------

/// The full Jet-valued square AO matrix of a builder kind, placed pair by
/// pair exactly as `jet::builder::materialize` places its blocks.
fn jet_square_matrix<const D: usize, const O: usize, const N: usize>(
    seed: &CartesianOverlapSeed,
    geometry: &SeededGeometry<Jet<D, O, N>>,
    kind: MatrixKind,
    nao: usize,
) -> Result<JetMat<Jet<D, O, N>>> {
    // design §12 PERF instrumentation. design §12 (the heavy-gate backlog) entry 1 names
    // the suspect — "the periodic density-Jet frozen functional's per-image
    // cost, not the assembly around it" — and measured it at a factor 295 per
    // triple against the identical two atoms with no lattice. THIS is where
    // that per-image cost lives: `per_pair_block` sums the images of one shell
    // pair. Splitting the builder construction from the pair loop is what says
    // whether the 295 is the image sums or the seed.
    let _profile = crate::profiler::profile_scope("frozen.jet_matrix");
    let builder = {
        let _build = crate::profiler::profile_scope("frozen.jet_matrix.builder");
        seed.builder(geometry, kind)?
    };
    let shells = seed.shells();
    let mut out = jet_zeros::<D, O, N>(nao, nao);
    // Accumulated on the stack and recorded ONCE: the pair loop is
    // `O(nshell²)` and the profiler's per-scope mutex would both dominate the
    // measurement and serialize it (`profiler::record_batch`).
    let profiling = crate::profiler::profile_enabled();
    let mut pair_calls = 0u64;
    let mut pair_total = std::time::Duration::ZERO;
    // The pair blocks are independent, so they are built in parallel, a chunk
    // at a time (design §12 PERF), and written below in the serial loop's pair
    // order — each block is written to its own entries, so the matrix is the
    // serial one whatever the schedule.
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
        .collect();
    for chunk in pairs.chunks(FROZEN_PAIR_CHUNK) {
        use rayon::prelude::*;
        let built: Vec<_> = chunk
            .par_iter()
            .map(|&(left, right)| {
                let started = profiling.then(std::time::Instant::now);
                let block = builder.per_pair_block(left, right);
                (block, started.map(|started| started.elapsed()))
            })
            .collect();
        for (&(left, right), (block, elapsed)) in chunk.iter().zip(built) {
            let block = block?;
            if let Some(elapsed) = elapsed {
                pair_total += elapsed;
                pair_calls += 1;
            }
            let (row_offset, col_offset) = (shells[left].ao_offset, shells[right].ao_offset);
            for (i, row) in block.iter().enumerate() {
                for (j, jet) in row.iter().enumerate() {
                    out[row_offset + i][col_offset + j] = *jet;
                    if row_offset != col_offset {
                        out[col_offset + j][row_offset + i] = *jet;
                    }
                }
            }
        }
    }
    crate::profiler::record_batch("frozen.jet_matrix.per_pair_block", pair_calls, pair_total);
    Ok(out)
}

/// How many shell (or projector–shell) pairs the frozen functional's
/// parallel pair loops build before placing or accumulating them in pair
/// order — the `jet::builder::materialize` chunk, which bounds the blocks
/// alive at once.
const FROZEN_PAIR_CHUNK: usize = 64;

/// The Jet-valued ACP projector–AO overlap `B(t)` (`nproj × nao`).
fn jet_projector_matrix<const D: usize, const O: usize, const N: usize>(
    seed: &CartesianOverlapSeed,
    geometry: &SeededGeometry<Jet<D, O, N>>,
    nao: usize,
) -> Result<JetMat<Jet<D, O, N>>> {
    let builder = seed.builder(geometry, MatrixKind::AcpProjectorOverlap)?;
    let projectors = builder.projectors().clone();
    let shells = seed.shells();
    let mut out = jet_zeros::<D, O, N>(projectors.rows(), nao);
    // Independent blocks, each written to its own entries: built in parallel
    // a chunk at a time and placed in the serial loop's order (see
    // `jet_square_matrix`).
    let pairs: Vec<(usize, usize)> = (0..projectors.specs.len())
        .flat_map(|p| (0..shells.len()).map(move |s| (p, s)))
        .collect();
    for chunk in pairs.chunks(FROZEN_PAIR_CHUNK) {
        use rayon::prelude::*;
        let built: Vec<_> = chunk
            .par_iter()
            .map(|&(p, s)| builder.per_pair_block(p, s))
            .collect();
        for (&(p, s), block) in chunk.iter().zip(built) {
            let block = block?;
            let (projector, shell) = (&projectors.specs[p], &shells[s]);
            for (i, row) in block.iter().enumerate() {
                for (j, jet) in row.iter().enumerate() {
                    out[projector.row_offset + i][shell.ao_offset + j] = *jet;
                }
            }
        }
    }
    Ok(out)
}

/// `Σ_p w_p Σ_μν B_pμ P_μν B_pν` — the ACP energy at fixed `P`
/// (`formula::acp::acp_energy_fock_weighted`, energy part; unit weights
/// without a weight table).
fn acp_energy_jet<const D: usize, const O: usize, const N: usize>(
    b: &JetMat<Jet<D, O, N>>,
    weights: Option<&[f64]>,
    density: &JetMat<Jet<D, O, N>>,
) -> Jet<D, O, N> {
    let mut energy = Jet::<D, O, N>::constant(0.0);
    let nao = density.len();
    for (p, row) in b.iter().enumerate() {
        let weight = weights.map_or(1.0, |w| w[p]);
        for nu in 0..nao {
            let mut bp = Jet::<D, O, N>::constant(0.0);
            for mu in 0..nao {
                bp += row[mu] * density[mu][nu];
            }
            energy += bp * row[nu] * weight;
        }
    }
    energy
}

// ---------------------------------------------------------------------------
// The Mulliken chain at fixed P
// ---------------------------------------------------------------------------

/// `q_sh(t) = q_ref,sh − Σ_{μ∈sh} Σ_ν P_μν S_μν(t)` (the production
/// `mulliken_shell_charges` over the Jet overlap).
fn mulliken_shell_charges_jet<const D: usize, const O: usize, const N: usize>(
    overlap: &JetMat<Jet<D, O, N>>,
    density: &JetMat<Jet<D, O, N>>,
    ao_shell: &[usize],
    reference: &[f64],
) -> Vec<Jet<D, O, N>> {
    let nao = density.len();
    let mut populations = vec![Jet::<D, O, N>::constant(0.0); reference.len()];
    for mu in 0..nao {
        let mut population = Jet::<D, O, N>::constant(0.0);
        for nu in 0..nao {
            population += overlap[mu][nu] * density[mu][nu];
        }
        populations[ao_shell[mu]] += population;
    }
    reference
        .iter()
        .zip(populations.iter())
        .map(|(&r, &p)| Jet::<D, O, N>::constant(r) - p)
        .collect()
}

fn atom_sums_jet<const D: usize, const O: usize, const N: usize>(
    values: &[Jet<D, O, N>],
    shell_atoms: &[usize],
    nat: usize,
) -> Vec<Jet<D, O, N>> {
    let mut sums = vec![Jet::<D, O, N>::constant(0.0); nat];
    for (shell, &atom) in shell_atoms.iter().enumerate() {
        sums[atom] += values[shell];
    }
    sums
}

// ---------------------------------------------------------------------------
// The charge family
// ---------------------------------------------------------------------------

/// The effective-Coulomb shell hardness `η_s(CN^H0_atom(s)(t))` per shell
/// (zero for an inactive shell, exactly as `required_effective_coulomb_eta`).
fn shell_eta_jet<const D: usize, const O: usize, const N: usize>(
    inputs: &ChargeInputs,
    shells: &[ShellBasis],
    cn_h0: &[Jet<D, O, N>],
    hardness_scale: Option<&[Jet<D, O, N>]>,
    hubbard_scale: Option<&[Jet<D, O, N>]>,
) -> Vec<Jet<D, O, N>> {
    shells
        .iter()
        .enumerate()
        .map(|(s, shell)| {
            if inputs.active[s] {
                let eta = gxtb_effective_coulomb_eta(
                    inputs.hardness_base[s],
                    inputs.hubbard_cn_scale[s],
                    cn_h0[shell.atom_index],
                );
                // `shell_hubbard` (the analytic force-loss adjoint) is MULTIPLICATIVE on `U_s`, and
                // `η_s = U_s·(1 + k_s(√CN − √ε))` is homogeneous of degree one
                // in `U_s`, so scaling the assembled `η` IS scaling the
                // parameter — exactly, at every Jet order. Absent the seed the
                // value above is returned unmultiplied.
                let eta = match hardness_scale {
                    Some(scale) => eta * scale[s],
                    None => eta,
                };
                // `hubbard` (the Hubbard force adjoint) is MULTIPLICATIVE on the ATOMIC
                // `U_A`, and `U_s = U_A·S_{A,l}`, so `η_s` is homogeneous of
                // degree one in `U_A` for the same reason it is in `U_s`.
                // This is read site 1 of 2; the MFX exchange hardness in
                // `exchange_kernels_jet` is the other, and the seed is placed
                // at BOTH or the column is wrong with every shape intact.
                match hubbard_scale {
                    Some(scale) => eta * scale[shell.atom_index],
                    None => eta,
                }
            } else {
                Jet::<D, O, N>::constant(0.0)
            }
        })
        .collect()
}

/// The periodic `γ2(t)` shell kernel: the Ewald long range over the seeded
/// rows, the short-range image difference `γ(r, η_i, η_j) − 1/r`, and the
/// molecular onsite kernel on same-atom pairs — `build_charge_gamma2_periodic`
/// over the seed.
pub(crate) fn gamma2_jet<const D: usize, const O: usize, const N: usize>(
    inputs: &ChargeInputs,
    shells: &[ShellBasis],
    geometry: &SeededGeometry<Jet<D, O, N>>,
    eta: &[Jet<D, O, N>],
    phase: ReciprocalPhase,
) -> Result<JetMat<Jet<D, O, N>>> {
    let nshell = shells.len();
    let positions = &geometry.positions;
    let mut gamma = jet_zeros::<D, O, N>(nshell, nshell);
    let Some(ewald_base) = inputs.ewald.as_ref() else {
        // MOLECULAR (the generic frozen-energy engine): the production `build_charge_gamma2` pair loop —
        // the effective-Coulomb kernel on the direct shell distance, every
        // pair, no cutoff; a same-atom pair is `r = 0` as a CONSTANT (the
        // production `shell_distance` is exactly `0.0` there), never the Jet
        // norm of a zero vector, whose derivative would be singular.
        for i in 0..nshell {
            if !inputs.active[i] {
                continue;
            }
            for j in i..nshell {
                if !inputs.active[j] {
                    continue;
                }
                let atom_i = shells[i].atom_index;
                let atom_j = shells[j].atom_index;
                let r = if atom_i == atom_j {
                    Jet::<D, O, N>::constant(0.0)
                } else {
                    jet_norm(&[
                        positions[atom_i][0] - positions[atom_j][0],
                        positions[atom_i][1] - positions[atom_j][1],
                        positions[atom_i][2] - positions[atom_j][2],
                    ])
                };
                let value = gxtb_effective_coulomb_gamma(r, eta[i], eta[j], inputs.gexp);
                gamma[i][j] = value;
                gamma[j][i] = value;
            }
        }
        return Ok(gamma);
    };
    let rows = geometry
        .lattice
        .as_ref()
        .ok_or_else(|| invalid("γ2 over the seed needs the seeded lattice rows".to_string()))?;
    let ewald = ewald_base.lift(rows, phase);
    let translations: Vec<[Jet<D, O, N>; 3]> = inputs
        .gamma_images
        .iter()
        .map(|image| translation_of(geometry, image))
        .collect::<Result<_>>()?;
    for i in 0..nshell {
        if !inputs.active[i] {
            continue;
        }
        for j in i..nshell {
            if !inputs.active[j] {
                continue;
            }
            let atom_i = shells[i].atom_index;
            let atom_j = shells[j].atom_index;
            let base = [
                positions[atom_i][0] - positions[atom_j][0],
                positions[atom_i][1] - positions[atom_j][1],
                positions[atom_i][2] - positions[atom_j][2],
            ];
            let mut value = ewald.pair_potential(base, atom_i == atom_j);
            if atom_i == atom_j {
                value += gxtb_effective_coulomb_gamma(
                    Jet::<D, O, N>::constant(0.0),
                    eta[i],
                    eta[j],
                    inputs.gexp,
                );
            }
            for (image, t) in inputs.gamma_images.iter().zip(translations.iter()) {
                if atom_i == atom_j && image.is_home() {
                    continue;
                }
                let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = jet_norm(&shifted);
                if r.value() <= 1.0e-12 || r.value() > inputs.sr_cutoff {
                    continue;
                }
                value += gxtb_effective_coulomb_gamma(r, eta[i], eta[j], inputs.gexp) - 1.0 / r;
            }
            gamma[i][j] = value;
            gamma[j][i] = value;
        }
    }
    Ok(gamma)
}

/// The periodic third-order two-body kernel `τ3(t)` over the seed
/// (`build_charge_tau3`, periodic branch).
pub(crate) fn tau3_jet<const D: usize, const O: usize, const N: usize>(
    inputs: &ChargeInputs,
    shells: &[ShellBasis],
    geometry: &SeededGeometry<Jet<D, O, N>>,
    eta: &[Jet<D, O, N>],
) -> Result<JetMat<Jet<D, O, N>>> {
    let nshell = shells.len();
    let positions = &geometry.positions;
    let mut tau = jet_zeros::<D, O, N>(nshell, nshell);
    let translations: Vec<[Jet<D, O, N>; 3]> = inputs
        .gamma_images
        .iter()
        .map(|image| translation_of(geometry, image))
        .collect::<Result<_>>()?;
    for i in 0..nshell {
        if !inputs.active[i] {
            continue;
        }
        for j in i..nshell {
            if !inputs.active[j] {
                continue;
            }
            let sum = eta[i] + eta[j];
            if sum.value() <= 1.0e-12 {
                continue;
            }
            let h = 2.0 * eta[i] * eta[j] / sum;
            let same_atom = shells[i].atom_index == shells[j].atom_index;
            let mut value = Jet::<D, O, N>::constant(0.0);
            if same_atom {
                value += -TAU3_ONSITE_COEFF * h * h;
            }
            let atom_i = shells[i].atom_index;
            let atom_j = shells[j].atom_index;
            let base = [
                positions[atom_i][0] - positions[atom_j][0],
                positions[atom_i][1] - positions[atom_j][1],
                positions[atom_i][2] - positions[atom_j][2],
            ];
            for (image, t) in inputs.gamma_images.iter().zip(translations.iter()) {
                if same_atom && image.is_home() {
                    continue;
                }
                let shifted = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = jet_norm(&shifted);
                if !(1.0e-12..=inputs.sr_cutoff).contains(&r.value()) {
                    continue;
                }
                let u = r / h;
                let x = TAU3_OFFSITE_DECAY * u;
                let exp_term = (-x).exp();
                value += TAU3_OFFSITE_PREF * u * exp_term * (1.0 - 0.5 * x);
            }
            tau[i][j] = value;
            tau[j][i] = value;
        }
    }
    Ok(tau)
}

/// `μ_s(CN) = ipea_s (1 + slope (√(CN + ε) − offset))` (or the legacy
/// `√(1 + CN) − 1` form) — `GxtbParameterView::shell_ipea` over a Jet CN.
fn shell_ipea_jet<const D: usize, const O: usize, const N: usize>(
    base: f64,
    slope: f64,
    cn: Jet<D, O, N>,
    legacy: bool,
) -> Jet<D, O, N> {
    let shift = if legacy {
        (cn + 1.0).sqrt() - 1.0
    } else {
        (cn + 1.0e-12).sqrt() - 1.0e-6
    };
    (shift * slope + 1.0) * base
}

/// Every charge-family sector on the seed, in `charge_stage` order.
#[allow(clippy::too_many_arguments)]
fn charge_family_jet<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    ctx: &FrozenContext<'_>,
    inputs: &ChargeInputs,
    geometry: &SeededGeometry<Jet<GD, GO, GN>>,
    q_shell: &[Jet<D, O, N>],
    q_atom: &[Jet<D, O, N>],
    phase: ReciprocalPhase,
    out: &mut Vec<SectorEnergy<Jet<D, O, N>>>,
) -> Result<()> {
    let shells = ctx.seed.shells();
    let shell_atoms = &ctx.potential.shell_atoms;
    let nshell = shells.len();
    let eta = shell_eta_jet(
        inputs,
        shells,
        &geometry.cn_h0,
        geometry.parameters.shell_hardness_scale.as_deref(),
        geometry.parameters.atom_hubbard_scale.as_deref(),
    );

    if let Some(ipea) = &inputs.ipea {
        let (kdis, kx, ks) = inputs.switch;
        let mut energy = Jet::<D, O, N>::constant(0.0);
        for (s, shell) in shells.iter().enumerate() {
            let atom = shell_atoms[s];
            let mu = shell_ipea_jet(
                ipea[s].0,
                ipea[s].1,
                promote(&geometry.cn_h0[shell.atom_index]),
                inputs.ipea_legacy,
            );
            let switch = first_order_switch(q_atom[atom], kdis, kx, ks);
            energy += mu * switch * q_shell[s];
        }
        out.push(SectorEnergy {
            name: "charge.first_onsite",
            energy,
        });
    }

    if inputs.include_second || inputs.include_first_offsite || inputs.include_reference {
        let gamma = {
            let _gamma = crate::profiler::profile_scope("frozen.charge.gamma2");
            promote_matrix(&gamma2_jet(inputs, shells, geometry, &eta, phase)?)
        };
        if inputs.include_first_offsite {
            let mut energy = Jet::<D, O, N>::constant(0.0);
            for i in 0..nshell {
                for j in 0..nshell {
                    if shell_atoms[i] == shell_atoms[j] {
                        continue;
                    }
                    energy -= q_shell[i] * inputs.delta_reference[j] * gamma[j][i];
                }
            }
            out.push(SectorEnergy {
                name: "charge.first_offsite",
                energy,
            });
        }
        if inputs.include_second {
            let mut energy = Jet::<D, O, N>::constant(0.0);
            for i in 0..nshell {
                let mut potential = Jet::<D, O, N>::constant(0.0);
                for j in 0..nshell {
                    potential += gamma[i][j] * q_shell[j];
                }
                energy += q_shell[i] * potential;
            }
            let mut energy = energy * 0.5;
            if inputs.include_reference {
                let mut reference = Jet::<D, O, N>::constant(0.0);
                for i in 0..nshell {
                    for j in 0..nshell {
                        if shell_atoms[i] == shell_atoms[j] {
                            continue;
                        }
                        reference += q_shell[i] * inputs.delta_reference[j] * gamma[j][i];
                    }
                }
                energy += reference;
            }
            out.push(SectorEnergy {
                name: "charge.second",
                energy,
            });
        }
    }

    let gamma3: Vec<_> = inputs
        .gamma3
        .iter()
        .enumerate()
        .map(|(s, &base)| {
            Jet::<D, O, N>::constant(base)
                + geometry
                    .parameters
                    .shell_gamma3_shift
                    .as_ref()
                    .map_or(Jet::<D, O, N>::constant(0.0), |delta| promote(&delta[s]))
        })
        .collect();
    if inputs.third_onsite {
        let mut energy = Jet::<D, O, N>::constant(0.0);
        for s in 0..nshell {
            let q = q_shell[s];
            energy += q * q * q * (gamma3[s] / 3.0);
        }
        out.push(SectorEnergy {
            name: "charge.third_onsite",
            energy,
        });
    }

    if inputs.include_third_twobody {
        let tau = {
            let _tau = crate::profiler::profile_scope("frozen.charge.tau3");
            promote_matrix(&tau3_jet(inputs, shells, geometry, &eta)?)
        };
        let mut energy = Jet::<D, O, N>::constant(0.0);
        for i in 0..nshell {
            let mut u = Jet::<D, O, N>::constant(0.0);
            for j in 0..nshell {
                u += tau[i][j] * q_shell[j];
            }
            energy += q_shell[i] * q_shell[i] * u * (gamma3[i] / 3.0);
        }
        out.push(SectorEnergy {
            name: "charge.third_twobody",
            energy,
        });
    }

    if let Some(gamma4) = &inputs.gamma4 {
        let mut energy = Jet::<D, O, N>::constant(0.0);
        for s in 0..nshell {
            energy += e_fourth(q_shell[s], gamma4[s]);
        }
        out.push(SectorEnergy {
            name: "charge.fourth",
            energy,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Repulsion
// ---------------------------------------------------------------------------

/// `½ z(Q(t))ᵀ M(t) z(Q(t))` with `M_ij = Σ_T' K(|r_ij + T|, α_i(CN), α_j(CN))`
/// (`repulsion_matrix_images` + `repulsion_matrix_energy_potential`).
fn repulsion_energy_jet<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    inputs: &RepulsionInputs,
    geometry: &SeededGeometry<Jet<GD, GO, GN>>,
    q_atom: &[Jet<D, O, N>],
) -> Result<Jet<D, O, N>> {
    let nat = geometry.positions.len();
    // `repulsion_alpha` and `repulsion_zeff` (the analytic force-loss adjoint) are MULTIPLICATIVE
    // on `α₀` and `Z₀`, and `α(CN) = α₀(1 + k_CN(√CN − √ε))` and
    // `Z(q) = Z₀(1 − k_q q)` are homogeneous of degree one in them, so scaling
    // the assembled Jet IS scaling the parameter at every order. The
    // derivative `dα/dCN` the value path also returns is not read here (the
    // Jet carries the CN dependence itself), so there is nothing else to
    // scale.
    let alpha_scale = geometry.parameters.atom_repulsion_alpha_scale.as_deref();
    let zeff_scale = geometry.parameters.atom_repulsion_zeff_scale.as_deref();
    let alpha: Vec<Jet<GD, GO, GN>> = (0..nat)
        .map(|i| {
            let value = repulsion_scaled_alpha(inputs.elements[i], geometry.cn_h0[i]).alpha;
            match alpha_scale {
                Some(scale) => value * scale[i],
                None => value,
            }
        })
        .collect();
    let zeff: Vec<Jet<D, O, N>> = (0..nat)
        .map(|i| {
            let value = repulsion_scaled_zeff(inputs.elements[i], q_atom[i]).zeff;
            match zeff_scale {
                Some(scale) => value * promote(&scale[i]),
                None => value,
            }
        })
        .collect();
    let matrix: JetMat<Jet<D, O, N>> =
        promote_matrix(&repulsion_matrix_jet(inputs, geometry, &alpha)?);
    let mut energy = Jet::<D, O, N>::constant(0.0);
    for i in 0..nat {
        let mut adjoint = Jet::<D, O, N>::constant(0.0);
        for j in 0..nat {
            adjoint += matrix[i][j] * zeff[j];
        }
        energy += zeff[i] * adjoint;
    }
    Ok(energy * 0.5)
}

/// The image-summed repulsion pair-kernel matrix
/// `M_ij(t) = Σ_T' K(|r_ij + T|, α_i, α_j)` over the seed
/// (`repulsion_matrix_images`; the home self-pair skipped) for the given
/// per-atom `α(t)` — the table [`repulsion_energy_jet`] contracts with
/// `z(Q(t))` and the frozen-kernel Jet (`response::kernel_jet`, the periodic frozen-kernel Jet) maps
/// through `dZ/dq` into its Fock channel.
pub(crate) fn repulsion_matrix_jet<const D: usize, const O: usize, const N: usize>(
    inputs: &RepulsionInputs,
    geometry: &SeededGeometry<Jet<D, O, N>>,
    alpha: &[Jet<D, O, N>],
) -> Result<JetMat<Jet<D, O, N>>> {
    let nat = geometry.positions.len();
    let positions = &geometry.positions;
    let translations: Vec<[Jet<D, O, N>; 3]> = inputs
        .images
        .iter()
        .map(|image| translation_of(geometry, image))
        .collect::<Result<_>>()?;
    let mut matrix = jet_zeros::<D, O, N>(nat, nat);
    for i in 0..nat {
        for j in i..nat {
            let rij = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let mut accumulated = Jet::<D, O, N>::constant(0.0);
            for (image, t) in inputs.images.iter().zip(translations.iter()) {
                if i == j && image.is_home() {
                    continue;
                }
                let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                let r = jet_norm(&shifted);
                if r.value() <= 1.0e-14 || r.value() > inputs.cutoff {
                    continue;
                }
                accumulated += pair_kernel_value(
                    r,
                    alpha_pair(alpha[i], alpha[j]),
                    inputs.elements[i],
                    inputs.elements[j],
                    &inputs.pair,
                );
            }
            matrix[i][j] = accumulated;
            matrix[j][i] = accumulated;
        }
    }
    Ok(matrix)
}

// ---------------------------------------------------------------------------
// D4: the SCF pairwise piece and the ATM triple sum
// ---------------------------------------------------------------------------

/// The plain erf coordination number of the D4 model (steepness 7.5, 40
/// bohr, no EN factor) over the seed — `periodic_coordination_sum`'s walk.
pub(crate) fn d4_coordination_jet<const D: usize, const O: usize, const N: usize>(
    inputs: &D4Inputs,
    geometry: &SeededGeometry<Jet<D, O, N>>,
) -> Result<Vec<Jet<D, O, N>>> {
    let nat = geometry.positions.len();
    let positions = &geometry.positions;
    let mut values = vec![Jet::<D, O, N>::constant(0.0); nat];
    for image in &inputs.cn_images {
        let t = translation_of(geometry, image)?;
        for i in 0..nat {
            for j in 0..nat {
                if image.is_home() && i == j {
                    continue;
                }
                let delta = [
                    positions[i][0] - positions[j][0] + t[0],
                    positions[i][1] - positions[j][1] + t[1],
                    positions[i][2] - positions[j][2] + t[2],
                ];
                let r = jet_norm(&delta);
                if r.value() <= 1.0e-12 || r.value() > inputs.cn_cutoff {
                    continue;
                }
                values[i] += crate::coordination::d4_erf_count(
                    r,
                    inputs.rcov[i] + inputs.rcov[j],
                    7.5,
                    inputs.denominator_exponent,
                );
            }
        }
    }
    Ok(values)
}

/// The SCF pairwise D4 energy at fixed charges — the energy part of
/// `d4srev_pairwise_scf_energy_potential_images` — plus the neutral xtb ATM
/// triple sum of `d4_xtb_atm_energy_gradient_images`, both on the seeded
/// geometry and the seeded D4 CN.
fn d4_energy_jet<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    inputs: &D4Inputs,
    geometry: &SeededGeometry<Jet<GD, GO, GN>>,
    q_atom: &[Jet<D, O, N>],
) -> Result<(Jet<D, O, N>, Jet<D, O, N>)> {
    use crate::formula::d4srev::{
        d4_screened_inverse_radius, d4srev_pairwise_reference_weight_values,
        xtb_screened_edge_damping_value,
    };
    const GWCUT: f64 = 1.0e-7;
    let nat = geometry.positions.len();
    let positions = &geometry.positions;
    let params = inputs.params;
    let cn = d4_coordination_jet(inputs, geometry)?;

    // --- SCF pairwise ------------------------------------------------------
    let scf_translations: Vec<[Jet<GD, GO, GN>; 3]> = inputs
        .scf_images
        .iter()
        .map(|image| translation_of(geometry, image))
        .collect::<Result<_>>()?;
    let mut scf_energy = Jet::<D, O, N>::constant(0.0);
    for iat in 0..nat {
        for jat in 0..nat {
            let r4r2_i = inputs.scf_tables[iat]
                .states
                .first()
                .map(|s| s.r4r2)
                .unwrap_or(0.0);
            let r4r2_j = inputs.scf_tables[jat]
                .states
                .first()
                .map(|s| s.r4r2)
                .unwrap_or(0.0);
            let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
            let weights_i = d4srev_pairwise_reference_weight_values(
                promote(&cn[iat]),
                q_atom[iat],
                &inputs.scf_tables[iat],
                inputs.atomic_numbers[jat],
                true,
            );
            let weights_j = d4srev_pairwise_reference_weight_values(
                promote(&cn[jat]),
                q_atom[jat],
                &inputs.scf_tables[jat],
                inputs.atomic_numbers[iat],
                true,
            );
            let mut c6_sum = Jet::<D, O, N>::constant(0.0);
            let mut any = false;
            for (iref, wi) in weights_i.iter().enumerate() {
                for (jref, wj) in weights_j.iter().enumerate() {
                    if wi.value().abs() * wj.value().abs() < GWCUT {
                        continue;
                    }
                    any = true;
                    c6_sum += *wi * *wj * inputs.scf_ref_c6[iat][jat][iref][jref];
                }
            }
            if !any {
                continue;
            }
            let rij = [
                positions[iat][0] - positions[jat][0],
                positions[iat][1] - positions[jat][1],
                positions[iat][2] - positions[jat][2],
            ];
            let mut dispersion = Jet::<GD, GO, GN>::constant(0.0);
            for (image, t) in inputs.scf_images.iter().zip(scf_translations.iter()) {
                if iat == jat && image.is_home() {
                    continue;
                }
                let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                let r = jet_norm(&shifted);
                if r.value() <= 1.0e-14 || r.value() > inputs.scf_cutoff {
                    continue;
                }
                let inv_reff = d4_screened_inverse_radius(r, rdamp, params);
                let inv6 = inv_reff.powi(6);
                let inv8 = inv_reff.powi(8);
                dispersion -= params.base.s6 * inv6 + params.base.s8 * inv8;
            }
            scf_energy += promote::<GD, GO, GN, D, O, N>(&dispersion) * c6_sum * 0.5;
        }
    }

    // --- ATM ---------------------------------------------------------------
    let zero = Jet::<GD, GO, GN>::constant(0.0);
    let mut c6 = jet_zeros::<GD, GO, GN>(nat, nat);
    for i in 0..nat {
        for j in i..nat {
            let weights_i = d4srev_pairwise_reference_weight_values(
                cn[i],
                zero,
                &inputs.atm_tables[i],
                inputs.atomic_numbers[j],
                true,
            );
            let weights_j = d4srev_pairwise_reference_weight_values(
                cn[j],
                zero,
                &inputs.atm_tables[j],
                inputs.atomic_numbers[i],
                true,
            );
            let mut value = Jet::<GD, GO, GN>::constant(0.0);
            for (iref, wi) in weights_i.iter().enumerate() {
                for (jref, wj) in weights_j.iter().enumerate() {
                    value += *wi * *wj * inputs.atm_ref_c6[i][j][iref][jref];
                }
            }
            c6[i][j] = value;
            c6[j][i] = value;
        }
    }
    // The edges `i@0 – j@n` within the cutoff: `[r², r⁻², (damping)³ r⁻³]`,
    // listed and by image. An angle needs nothing else, so the damping is
    // evaluated once per edge and not once per triangle.
    type Edge<const D: usize, const O: usize, const N: usize> = [Jet<D, O, N>; 3];
    let cutoff2 = inputs.atm_cutoff * inputs.atm_cutoff;
    let reach = inputs
        .atm_images
        .iter()
        .flat_map(|image| image.n)
        .fold(0, |m, n| m.max(n.abs()));
    // Differences of two images reach twice as far.
    let side = (4 * reach + 1) as usize;
    let slot = |n: [i32; 3]| {
        n.iter()
            .fold(0, |index, &x| index * side + (x + 2 * reach) as usize)
    };
    const NONE: u32 = u32::MAX;
    let translations: Vec<[Jet<GD, GO, GN>; 3]> = inputs
        .atm_images
        .iter()
        .map(|image| translation_of(geometry, image))
        .collect::<Result<_>>()?;
    let mut edges: Vec<Vec<([i32; 3], Edge<GD, GO, GN>)>> = vec![Vec::new(); nat * nat];
    let mut by_image: Vec<Vec<u32>> = vec![Vec::new(); nat * nat];
    for i in 0..nat {
        for j in i..nat {
            if c6[i][j].value() == 0.0 {
                continue;
            }
            let radius = (3.0 * inputs.r4r2[i] * inputs.r4r2[j]).sqrt();
            let index = i * nat + j;
            by_image[index] = vec![NONE; side * side * side];
            for (image, t) in inputs.atm_images.iter().zip(&translations) {
                if j == i && image.is_home() {
                    continue;
                }
                let d: [Jet<GD, GO, GN>; 3] =
                    std::array::from_fn(|a| positions[j][a] - positions[i][a] + t[a]);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2.value() <= 1.0e-28 || r2.value() > cutoff2 {
                    continue;
                }
                let r = r2.sqrt();
                let inverse = 1.0 / r2;
                let damping = xtb_screened_edge_damping_value(r, radius, params) * inverse / r;
                by_image[index][slot(image.n)] = edges[index].len() as u32;
                edges[index].push((image.n, [r2, inverse, damping]));
            }
        }
    }
    let mut atm_energy = Jet::<GD, GO, GN>::constant(0.0);
    for i in 0..nat {
        for j in i..nat {
            for k in j..nat {
                let (ij, ik, jk) = (i * nat + j, i * nat + k, j * nat + k);
                if edges[ij].is_empty() || edges[ik].is_empty() || edges[jk].is_empty() {
                    continue;
                }
                let mut sum = Jet::<GD, GO, GN>::constant(0.0);
                for (n2, a) in &edges[ij] {
                    for (n3, b) in &edges[ik] {
                        let n = std::array::from_fn(|axis| n3[axis] - n2[axis]);
                        let third = by_image[jk][slot(n)];
                        if third == NONE {
                            continue;
                        }
                        let c = &edges[jk][third as usize].1;
                        let angle =
                            (a[0] + c[0] - b[0]) * (a[0] - c[0] + b[0]) * (c[0] + b[0] - a[0]);
                        let inverse = a[1] * b[1] * c[1];
                        sum += a[2] * b[2] * c[2] * (0.375 * angle * inverse + 1.0);
                    }
                }
                // c9 = −√|c6_ij c6_ik c6_jk| (`d4_three_body_c9`), and the
                // energy carries −c9. The ordered sum has a sixth of every
                // order of the atoms, and equal atoms have fewer orders.
                let orders = match (i == j, j == k) {
                    (false, false) => 6.0,
                    (true, true) => 1.0,
                    _ => 3.0,
                };
                let c9 = (c6[i][j] * c6[i][k] * c6[j][k]).abs().sqrt();
                atm_energy += c9 * sum * (params.base.s9 * orders / 6.0);
            }
        }
    }
    Ok((scf_energy, promote(&atm_energy)))
}

// ---------------------------------------------------------------------------
// The unified exchange energy
// ---------------------------------------------------------------------------

/// `mfx_offsite_gamma` over a Jet distance.
/// `w_seed` carries the `hubbard`-seeded exchange weight when the Route-A
/// seed placed that class, and is `None` otherwise. The two arms below read
/// identically on purpose: they differ only in the TYPE of the divisor, and
/// so in which `Div` runs. `Jet / f64` divides every Taylor coefficient,
/// while `Jet / Jet` keeps the value slot as the direct quotient but builds
/// the higher coefficients by convolving with the reciprocal — equal in the
/// value, not bit for bit above it. The unseeded arm therefore has to stay
/// the original `f64` division so no derivative this kernel feeds moves.
fn mfx_offsite_gamma_jet<const D: usize, const O: usize, const N: usize>(
    r: Jet<D, O, N>,
    w: f64,
    w_seed: Option<Jet<D, O, N>>,
    r0: f64,
    alpha: f64,
    omega: f64,
    k0: f64,
    k1: f64,
) -> Jet<D, O, N> {
    if r.value() == 0.0 {
        return Jet::<D, O, N>::constant(0.0);
    }
    let num = (omega * r).erf() * (1.0 - alpha) + alpha;
    let a = k0 + k1 * r0;
    let den = match w_seed {
        None => r + (-a * r).exp() / w,
        Some(ws) => r + (-a * r).exp() / ws,
    };
    num / den
}

/// The softmin-smoothed Γ-point pair kernel `γ̄ = Σ_T w_T γ(d_T)` over the
/// seeded lattice (`softmin_pair_kernel`'s value path).
fn softmin_kernel_jet<const D: usize, const O: usize, const N: usize>(
    rows: &[[Jet<D, O, N>; 3]; 3],
    reciprocal_rows: &[[Jet<D, O, N>; 3]; 3],
    periodicity: crate::periodic::Periodicity,
    home: [Jet<D, O, N>; 3],
    tau_sq: f64,
    kernel: impl Fn(Jet<D, O, N>) -> Jet<D, O, N>,
) -> Result<Jet<D, O, N>> {
    let images = softmin_images_masked(rows, reciprocal_rows, periodicity, home, tau_sq)?;
    let mut value = Jet::<D, O, N>::constant(0.0);
    for image in &images {
        value += image.weight * kernel(image.distance);
    }
    Ok(value)
}

pub(crate) struct ExchangeKernels<J> {
    pub(crate) g_shell: JetMat<J>,
    pub(crate) k_atom: JetMat<J>,
    pub(crate) lambda: JetMat<J>,
    pub(crate) ri: Vec<J>,
}

pub(crate) fn exchange_kernels_jet<const D: usize, const O: usize, const N: usize>(
    ctx: &FrozenContext<'_>,
    inputs: &ExchangeInputs,
    geometry: &SeededGeometry<Jet<D, O, N>>,
    q_shell: &[Jet<D, O, N>],
) -> Result<ExchangeKernels<Jet<D, O, N>>> {
    let shells = ctx.seed.shells();
    let nsh = shells.len();
    let nat = ctx.nat;
    // Periodic: the softmin image blend needs the seeded rows; molecular
    // (the generic frozen-energy engine): the direct kernels on the home distance, as the production
    // `build_mfx_gamma` / BOCORR builders evaluate them without a cell.
    let periodic = match (geometry.lattice.as_ref(), ctx.cell) {
        (Some(rows), Some(cell)) => {
            let volume = det(rows);
            Some((rows, reciprocal(rows, volume), cell.periodicity()))
        }
        (None, None) => None,
        _ => {
            return Err(invalid(
                "the exchange kernels over the seed: the seed and the context disagree on the \
                 cell"
                    .to_string(),
            ));
        }
    };
    let positions = &geometry.positions;

    // `hubbard` (the Hubbard force adjoint), READ SITE 2 of 2: the MFX exchange hardness
    // `U^x_s = U_A·ps_fock_shell_hubbard(Z_A, l)`, multiplicative in the
    // atomic `U_A` exactly like the charge hardness in `shell_eta_jet`. The
    // seed goes in BOTH or neither — half of it is a column that is wrong
    // with every shape intact.
    //
    // Unlike `fock_cscale`, the kernel is NOT linear in the weight: `w`
    // enters `mfx_offsite_gamma_jet` as `1/w` inside the denominator, so the
    // unit-coefficient factorization does not apply and the hardness has to
    // become a genuine Jet. That is also why every seeded quantity below is
    // an `Option` beside the original `f64` rather than a Jet replacing it:
    // `Jet / f64` divides each Taylor coefficient while `Jet / Jet`
    // convolves with the reciprocal, and the two agree ONLY in the value
    // slot — so routing the unseeded path through the Jet divisor would move
    // the derivative coefficients of every route that reads this kernel.
    //
    // `DIAG_MFX_U_DIRECT` makes `shell_hardness_exchange_for_atom` return
    // `ps_fock_shell_hubbard` ALONE, with no `U_A` in it. The seed is inert
    // under that diagnostic so the analytic column keeps agreeing with the
    // model that actually ran.
    let hubbard_scale = if crate::diagnostics::flag("DIAG_MFX_U_DIRECT") {
        None
    } else {
        geometry.parameters.atom_hubbard_scale.as_deref()
    };
    if let Some(scale) = hubbard_scale
        && scale.len() != nat
    {
        return Err(invalid(format!(
            "the exchange kernels over the seed: the `hubbard` parameter seed carries {} entries \
             for {nat} atoms",
            scale.len()
        )));
    }
    let hardness_seed: Option<Vec<Jet<D, O, N>>> = hubbard_scale.map(|scale| {
        (0..nsh)
            .map(|s| scale[shells[s].atom_index] * inputs.hardness[s])
            .collect()
    });

    let mut g_shell = jet_zeros::<D, O, N>(nsh, nsh);
    for i in 0..nsh {
        g_shell[i][i] = match &hardness_seed {
            None => Jet::<D, O, N>::constant(inputs.alpha * inputs.c_diag * inputs.hardness[i]),
            Some(u) => u[i] * (inputs.alpha * inputs.c_diag),
        };
        for j in (i + 1)..nsh {
            let xi = inputs.avg_exp[i].max(inputs.avg_exp[j]);
            let w = mfx_shell_weight(
                inputs.hardness[i],
                inputs.hardness[j],
                inputs.offdiag[i],
                inputs.offdiag[j],
                xi,
            );
            // The SAME `mfx_shell_weight`, instantiated at the Jet scalar —
            // the generic kernels the AES-dipole-scale force adjoint landed are what make this one
            // expression serve both.
            let w_seed = hardness_seed
                .as_ref()
                .map(|u| mfx_shell_weight(u[i], u[j], inputs.offdiag[i], inputs.offdiag[j], xi));
            let value = match inputs.mfx_r0[i][j] {
                None => {
                    if inputs.zero_onsite {
                        Jet::<D, O, N>::constant(0.0)
                    } else {
                        match w_seed {
                            None => Jet::<D, O, N>::constant(inputs.alpha * w),
                            Some(ws) => ws * inputs.alpha,
                        }
                    }
                }
                Some(r0) => {
                    let ai = shells[i].atom_index;
                    let aj = shells[j].atom_index;
                    let home = [
                        positions[ai][0] - positions[aj][0],
                        positions[ai][1] - positions[aj][1],
                        positions[ai][2] - positions[aj][2],
                    ];
                    let (alpha, omega, k0, k1) = (inputs.alpha, inputs.omega, inputs.k0, inputs.k1);
                    match &periodic {
                        Some((rows, reciprocal_rows, periodicity)) => softmin_kernel_jet(
                            rows,
                            reciprocal_rows,
                            *periodicity,
                            home,
                            inputs.tau_sq,
                            |r| mfx_offsite_gamma_jet(r, w, w_seed, r0, alpha, omega, k0, k1),
                        )?,
                        None => mfx_offsite_gamma_jet(
                            jet_norm(&home),
                            w,
                            w_seed,
                            r0,
                            alpha,
                            omega,
                            k0,
                            k1,
                        ),
                    }
                }
            };
            g_shell[i][j] = value;
            g_shell[j][i] = value;
        }
    }

    let mut k_atom = jet_zeros::<D, O, N>(nat, nat);
    for i in 0..nat {
        for j in (i + 1)..nat {
            let (r0, reference_distance, coeff) = inputs.bocorr_pairs[i][j];
            let home = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let damping_scale = inputs.damping_scale;
            // `fock_cscale` (the remaining force-adjoint classes) is MULTIPLICATIVE on the per-atom
            // `c_A`, and the BOCORR kernel `½·coeff·erfc(s(r−r0)/d)` is
            // EXACTLY LINEAR in `coeff` while `coeff_AB = ½(c_A + c_B)` is
            // exactly linear in the two table entries. So the seeded kernel is
            // the UNIT-coefficient kernel times the Jet `½(c_A t_A + c_B t_B)`
            // — exact at every Jet order, and with NO geometry in the
            // parameter factor, so the mixed `(R, Δp)` derivative is exact
            // too. Absent the seed the expression below is the original one
            // TERM FOR TERM: the `Option` is the branch, never a Jet `1`.
            let unit_coefficient =
                geometry
                    .parameters
                    .atom_fock_cscale_scale
                    .as_deref()
                    .map(|seed| {
                        (seed[i] * (0.5 * inputs.bocorr_atom_scale[i]))
                            + (seed[j] * (0.5 * inputs.bocorr_atom_scale[j]))
                    });
            let kernel_coefficient = match unit_coefficient {
                Some(_) => 1.0,
                None => coeff,
            };
            let value = match &periodic {
                Some((rows, reciprocal_rows, periodicity)) => softmin_kernel_jet(
                    rows,
                    reciprocal_rows,
                    *periodicity,
                    home,
                    inputs.tau_sq,
                    |r| {
                        gbocorr_kernel(r, r0, reference_distance, kernel_coefficient, damping_scale)
                    },
                )?,
                None => gbocorr_kernel(
                    jet_norm(&home),
                    r0,
                    reference_distance,
                    kernel_coefficient,
                    damping_scale,
                ),
            };
            let value = match unit_coefficient {
                Some(factor) => value * factor,
                None => value,
            };
            k_atom[i][j] = value;
            k_atom[j][i] = value;
        }
    }

    let mut lambda = jet_zeros::<D, O, N>(nsh, nsh);
    for i in 0..nsh {
        for j in 0..nsh {
            let factor =
                1.0 - (q_shell[i] * inputs.kq_shell[i] + q_shell[j] * inputs.kq_shell[j]) * 0.5;
            lambda[i][j] = factor * inputs.base_lambda[(i, j)];
        }
    }
    let ri: Vec<Jet<D, O, N>> = (0..nsh)
        .map(|l| {
            let lang = inputs.shell_l[l] as f64;
            lambda[l][l] / (2.0 * (2.0 * lang + 1.0))
        })
        .collect();
    Ok(ExchangeKernels {
        g_shell,
        k_atom,
        lambda,
        ri,
    })
}

/// `½ Tr[P K]` with `K = finalize_ktrue(kstage[P; S(t), kernels(t)])` — the
/// staged pipeline of `kfock_unified_with_adjoint`, energy part, over Jet
/// matrices.
fn unified_exchange_energy_jet<const D: usize, const O: usize, const N: usize>(
    inputs: &ExchangeInputs,
    kernels: &ExchangeKernels<Jet<D, O, N>>,
    overlap: &JetMat<Jet<D, O, N>>,
    density: &JetMat<Jet<D, O, N>>,
    ao_shell: &[usize],
) -> Jet<D, O, N> {
    let n = density.len();
    let ao_atom = &inputs.ao_atom;
    let shell_l = &inputs.shell_l;
    let (fxcross, fxdiag) = inputs.fx_scales;
    let symv_d_scale = inputs.symv_d_scale;
    let atom_scale = inputs.atom_scale;

    let shell_hadamard_add = |y: &mut JetMat<Jet<D, O, N>>, x: &JetMat<Jet<D, O, N>>| {
        for u in 0..n {
            for v in 0..n {
                y[u][v] += kernels.g_shell[ao_shell[u]][ao_shell[v]] * x[u][v];
            }
        }
    };
    let atom_hadamard_add = |y: &mut JetMat<Jet<D, O, N>>, x: &JetMat<Jet<D, O, N>>| {
        for u in 0..n {
            for v in 0..n {
                if ao_atom[u] != ao_atom[v] {
                    y[u][v] +=
                        kernels.k_atom[ao_atom[u]][ao_atom[v]] * x[u][v] * (-4.0 * atom_scale);
                }
            }
        }
    };
    let onsite_fx_hadamard_add = |y: &mut JetMat<Jet<D, O, N>>, x: &JetMat<Jet<D, O, N>>| {
        for u in 0..n {
            for v in 0..n {
                if ao_atom[u] == ao_atom[v] {
                    if u != v && ao_shell[u] == ao_shell[v] {
                        let r = kernels.ri[ao_shell[u]];
                        let fac = sameshell_ri_factor(ao_shell, ao_shell[u]);
                        y[u][v] += r * (x[v][u] * (fac + 2.0) - x[u][v] * 2.0);
                    } else {
                        let mut c = kernels.lambda[ao_shell[u]][ao_shell[v]] * 0.5;
                        if shell_l[ao_shell[u]].max(shell_l[ao_shell[v]]) >= 2 {
                            c *= if u == v { fxdiag } else { fxcross };
                        }
                        y[u][v] += c * x[v][u];
                    }
                }
            }
        }
    };
    let onsite_ri_hadamard_add = |y: &mut JetMat<Jet<D, O, N>>, x: &JetMat<Jet<D, O, N>>| {
        for u in 0..n {
            y[u][u] += kernels.ri[ao_shell[u]] * x[u][u] * -2.0;
        }
    };
    let onsite_fx_symv = |x: &[Jet<D, O, N>]| -> Vec<Jet<D, O, N>> {
        let mut y = vec![Jet::<D, O, N>::constant(0.0); n];
        for u in 0..n {
            for v in 0..n {
                if ao_atom[u] == ao_atom[v] {
                    let mut c = kernels.lambda[ao_shell[u]][ao_shell[v]];
                    if shell_l[ao_shell[u]].max(shell_l[ao_shell[v]]) >= 2 {
                        c *= symv_d_scale;
                    }
                    y[u] += c * x[v];
                }
            }
        }
        y
    };

    // P as a Jet matrix (constant or carrying density directions),
    // T1 = S·P, K1 = ½ T1·S.
    let p1 = density;
    let t1 = jet_mul_jet(overlap, density);
    let mut k1 = jet_mul_jet(&t1, overlap);
    for row in k1.iter_mut() {
        for value in row.iter_mut() {
            *value *= 0.5;
        }
    }
    let diag_p: Vec<Jet<D, O, N>> = (0..n).map(|i| p1[i][i]).collect();
    let diag_sp: Vec<Jet<D, O, N>> = (0..n).map(|i| t1[i][i]).collect();
    let diag_sps: Vec<Jet<D, O, N>> = (0..n).map(|i| k1[i][i] * 2.0).collect();
    let symv_p = onsite_fx_symv(&diag_p);
    let symv_sp = onsite_fx_symv(&diag_sp);
    let symv_sps = onsite_fx_symv(&diag_sps);

    let mut p2 = jet_zeros::<D, O, N>(n, n);
    shell_hadamard_add(&mut p2, &t1);
    atom_hadamard_add(&mut p2, &t1);
    onsite_fx_hadamard_add(&mut p2, &t1);
    onsite_ri_hadamard_add(&mut p2, &t1);
    for i in 0..n {
        p2[i][i] += symv_sp[i] * 0.5;
    }

    let mut kbase = jet_zeros::<D, O, N>(n, n);
    onsite_fx_hadamard_add(&mut kbase, &k1);
    onsite_ri_hadamard_add(&mut kbase, &k1);
    shell_hadamard_add(&mut kbase, &k1);
    for i in 0..n {
        kbase[i][i] += symv_sps[i] * 0.25;
    }

    let mut p3 = jet_zeros::<D, O, N>(n, n);
    shell_hadamard_add(&mut p3, p1);
    onsite_fx_hadamard_add(&mut p3, p1);
    onsite_ri_hadamard_add(&mut p3, p1);
    for i in 0..n {
        p3[i][i] += symv_p[i] * 0.5;
    }

    let half_s_p3 = jet_mul_jet(overlap, &p3);
    let mut t = p2;
    for (t_row, h_row) in t.iter_mut().zip(half_s_p3.iter()) {
        for (slot, value) in t_row.iter_mut().zip(h_row.iter()) {
            *slot += *value * 0.5;
        }
    }
    let ts = jet_mul_jet(&t, overlap);
    let mut kstage = kbase;
    for (k_row, ts_row) in kstage.iter_mut().zip(ts.iter()) {
        for (slot, value) in k_row.iter_mut().zip(ts_row.iter()) {
            *slot += *value;
        }
    }
    // finalize_ktrue and ½ Tr[P K].
    let mut energy = Jet::<D, O, N>::constant(0.0);
    for i in 0..n {
        for j in 0..n {
            let k = if i == j {
                kstage[i][i] * -0.25
            } else {
                (kstage[i][j] + kstage[j][i]) * -0.125
            };
            energy += k * density[i][j];
        }
    }
    energy * 0.5
}

// ---------------------------------------------------------------------------
// The spin-flip kernel over Jet-valued references and geometry (MRSF the ROKS/MRSF Hessians,
// theory §31.10)
// ---------------------------------------------------------------------------

/// The exchange stage `kstage[P; S(t), kernels(t)]` of
/// [`unified_exchange_energy_jet`], returned before `finalize_ktrue` so the
/// finalized FOCK (not only the energy) can be read: the same passes in the
/// same order. `½ Σ finalize(kstage) ∘ P` is that function's energy (the
/// the ROKS/MRSF Hessian gates compare the two).
fn unified_exchange_kstage_jet<const D: usize, const O: usize, const N: usize>(
    inputs: &ExchangeInputs,
    kernels: &ExchangeKernels<Jet<D, O, N>>,
    overlap: &JetMat<Jet<D, O, N>>,
    density: &JetMat<Jet<D, O, N>>,
    ao_shell: &[usize],
) -> JetMat<Jet<D, O, N>> {
    let n = density.len();
    let ao_atom = &inputs.ao_atom;
    let shell_l = &inputs.shell_l;
    let (fxcross, fxdiag) = inputs.fx_scales;
    let symv_d_scale = inputs.symv_d_scale;
    let atom_scale = inputs.atom_scale;
    let shell_hadamard_add = |y: &mut JetMat<Jet<D, O, N>>, x: &JetMat<Jet<D, O, N>>| {
        for u in 0..n {
            for v in 0..n {
                y[u][v] += kernels.g_shell[ao_shell[u]][ao_shell[v]] * x[u][v];
            }
        }
    };
    let atom_hadamard_add = |y: &mut JetMat<Jet<D, O, N>>, x: &JetMat<Jet<D, O, N>>| {
        for u in 0..n {
            for v in 0..n {
                if ao_atom[u] != ao_atom[v] {
                    y[u][v] +=
                        kernels.k_atom[ao_atom[u]][ao_atom[v]] * x[u][v] * (-4.0 * atom_scale);
                }
            }
        }
    };
    let onsite_fx_hadamard_add = |y: &mut JetMat<Jet<D, O, N>>, x: &JetMat<Jet<D, O, N>>| {
        for u in 0..n {
            for v in 0..n {
                if ao_atom[u] == ao_atom[v] {
                    if u != v && ao_shell[u] == ao_shell[v] {
                        let r = kernels.ri[ao_shell[u]];
                        let fac = sameshell_ri_factor(ao_shell, ao_shell[u]);
                        y[u][v] += r * (x[v][u] * (fac + 2.0) - x[u][v] * 2.0);
                    } else {
                        let mut c = kernels.lambda[ao_shell[u]][ao_shell[v]] * 0.5;
                        if shell_l[ao_shell[u]].max(shell_l[ao_shell[v]]) >= 2 {
                            c *= if u == v { fxdiag } else { fxcross };
                        }
                        y[u][v] += c * x[v][u];
                    }
                }
            }
        }
    };
    let onsite_ri_hadamard_add = |y: &mut JetMat<Jet<D, O, N>>, x: &JetMat<Jet<D, O, N>>| {
        for u in 0..n {
            y[u][u] += kernels.ri[ao_shell[u]] * x[u][u] * -2.0;
        }
    };
    let onsite_fx_symv = |x: &[Jet<D, O, N>]| -> Vec<Jet<D, O, N>> {
        let mut y = vec![Jet::<D, O, N>::constant(0.0); n];
        for u in 0..n {
            for v in 0..n {
                if ao_atom[u] == ao_atom[v] {
                    let mut c = kernels.lambda[ao_shell[u]][ao_shell[v]];
                    if shell_l[ao_shell[u]].max(shell_l[ao_shell[v]]) >= 2 {
                        c *= symv_d_scale;
                    }
                    y[u] += c * x[v];
                }
            }
        }
        y
    };
    let p1 = density;
    let t1 = jet_mul_jet(overlap, density);
    let mut k1 = jet_mul_jet(&t1, overlap);
    for row in k1.iter_mut() {
        for value in row.iter_mut() {
            *value *= 0.5;
        }
    }
    let diag_p: Vec<Jet<D, O, N>> = (0..n).map(|i| p1[i][i]).collect();
    let diag_sp: Vec<Jet<D, O, N>> = (0..n).map(|i| t1[i][i]).collect();
    let diag_sps: Vec<Jet<D, O, N>> = (0..n).map(|i| k1[i][i] * 2.0).collect();
    let symv_p = onsite_fx_symv(&diag_p);
    let symv_sp = onsite_fx_symv(&diag_sp);
    let symv_sps = onsite_fx_symv(&diag_sps);
    let mut p2 = jet_zeros::<D, O, N>(n, n);
    shell_hadamard_add(&mut p2, &t1);
    atom_hadamard_add(&mut p2, &t1);
    onsite_fx_hadamard_add(&mut p2, &t1);
    onsite_ri_hadamard_add(&mut p2, &t1);
    for i in 0..n {
        p2[i][i] += symv_sp[i] * 0.5;
    }
    let mut kbase = jet_zeros::<D, O, N>(n, n);
    onsite_fx_hadamard_add(&mut kbase, &k1);
    onsite_ri_hadamard_add(&mut kbase, &k1);
    shell_hadamard_add(&mut kbase, &k1);
    for i in 0..n {
        kbase[i][i] += symv_sps[i] * 0.25;
    }
    let mut p3 = jet_zeros::<D, O, N>(n, n);
    shell_hadamard_add(&mut p3, p1);
    onsite_fx_hadamard_add(&mut p3, p1);
    onsite_ri_hadamard_add(&mut p3, p1);
    for i in 0..n {
        p3[i][i] += symv_p[i] * 0.5;
    }
    let half_s_p3 = jet_mul_jet(overlap, &p3);
    let mut t = p2;
    for (t_row, h_row) in t.iter_mut().zip(half_s_p3.iter()) {
        for (slot, value) in t_row.iter_mut().zip(h_row.iter()) {
            *slot += *value * 0.5;
        }
    }
    let ts = jet_mul_jet(&t, overlap);
    let mut kstage = kbase;
    for (k_row, ts_row) in kstage.iter_mut().zip(ts.iter()) {
        for (slot, value) in k_row.iter_mut().zip(ts_row.iter()) {
            *slot += *value;
        }
    }
    kstage
}

/// The Jet objects the spin-flip kernel reads at one Jet-valued reference
/// and geometry: `S(t)` (the production metric), the exchange kernels of the
/// reference's total shell charges, and the transverse spin coupling.
pub(crate) struct SpinFlipJetFrame<'c, const D: usize, const O: usize, const N: usize> {
    overlap: JetMat<Jet<D, O, N>>,
    kernels: Option<ExchangeKernels<Jet<D, O, N>>>,
    exchange: Option<&'c ExchangeInputs>,
    coupling: Option<&'c [f64]>,
    ao_shell: &'c [usize],
    nshell: usize,
}

/// The stage tables of the unified exchange at one Taylor multi-index: the
/// metric and the kernel tuple `(γ, κ, λ, ri)` (DERIVATIVE values, `∂^α`).
/// The stage map is linear in the tuple and a homogeneous quadratic in `S`,
/// so its derivatives expand EXACTLY into production evaluations on these
/// coefficient tables (the device `kernel_jet` uses).
pub(crate) struct StageTables {
    pub(crate) overlap: Matrix,
    pub(crate) g_shell: Matrix,
    pub(crate) k_atom: Matrix,
    pub(crate) lambda: Matrix,
    pub(crate) ri: Vec<f64>,
}

impl<const D: usize, const O: usize, const N: usize> SpinFlipJetFrame<'_, D, O, N> {
    /// Mulliken shell populations of a symmetric Jet matrix on `S(t)`.
    fn populations(&self, x: &JetMat<Jet<D, O, N>>) -> Vec<Jet<D, O, N>> {
        let zero = vec![0.0; self.nshell];
        mulliken_shell_charges_jet(&self.overlap, x, self.ao_shell, &zero)
            .into_iter()
            .map(|q| -q)
            .collect()
    }

    /// `⟨Y, K_SF[Y]⟩` for a real transverse Jet density `Y` (theory §31.10):
    /// the non-collinear exchange `E_x^{NC}[Y] = −¼(⟨Y, stage[Y]⟩ + ⟨Yᵀ,
    /// stage[Yᵀ]⟩)` (the `ChainTrace` ring of `spin::noncollinear` on the blocks
    /// `P^{βα} = Y`, `P^{αβ} = Yᵀ`), plus in the covariant mode the transverse
    /// spin polarization `2 m(Y_s)ᵀ W m(Y_s)` on the symmetric part (the
    /// symmetrized Mulliken partition carries no `Y_a`).
    pub(crate) fn quadratic(&self, y: &JetMat<Jet<D, O, N>>, covariant: bool) -> Jet<D, O, N> {
        let n = y.len();
        let mut value = Jet::<D, O, N>::constant(0.0);
        if let (Some(inputs), Some(kernels)) = (self.exchange, self.kernels.as_ref()) {
            let transpose: JetMat<Jet<D, O, N>> =
                (0..n).map(|i| (0..n).map(|j| y[j][i]).collect()).collect();
            for x in [y, &transpose] {
                let stage =
                    unified_exchange_kstage_jet(inputs, kernels, &self.overlap, x, self.ao_shell);
                value += jet_trace_jets(x, &stage) * -0.25;
            }
        }
        if covariant && let Some(coupling) = self.coupling {
            let symmetric: JetMat<Jet<D, O, N>> = (0..n)
                .map(|i| (0..n).map(|j| (y[i][j] + y[j][i]) * 0.5).collect())
                .collect();
            let m = self.populations(&symmetric);
            for l in 0..self.nshell {
                for lp in 0..self.nshell {
                    value += m[l] * m[lp] * (2.0 * coupling[l * self.nshell + lp]);
                }
            }
        }
        value
    }

    /// The stage tables at one multi-index (see [`StageTables`]).
    ///
    /// # Errors
    /// A multi-index outside the truncation; an inactive exchange.
    pub(crate) fn tables(&self, alpha: &[u8; D]) -> Result<StageTables> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| invalid("the spin-flip frame has no exchange kernels".to_string()))?;
        let read = |m: &JetMat<Jet<D, O, N>>| -> Result<Matrix> {
            let rows = m.len();
            let cols = m.first().map_or(0, Vec::len);
            let mut out = Matrix::zeros(rows, cols);
            for (i, row) in m.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    out[(i, j)] = value.derivative(alpha).ok_or_else(|| {
                        invalid(format!(
                            "multi-index {alpha:?} outside the frame's truncation"
                        ))
                    })?;
                }
            }
            Ok(out)
        };
        Ok(StageTables {
            overlap: read(&self.overlap)?,
            g_shell: read(&kernels.g_shell)?,
            k_atom: read(&kernels.k_atom)?,
            lambda: read(&kernels.lambda)?,
            ri: kernels
                .ri
                .iter()
                .map(|value| {
                    value.derivative(alpha).ok_or_else(|| {
                        invalid(format!(
                            "multi-index {alpha:?} outside the frame's truncation"
                        ))
                    })
                })
                .collect::<Result<Vec<f64>>>()?,
        })
    }

    /// The transverse spin coupling `W` (shell × shell, row-major), if active.
    pub(crate) fn coupling(&self) -> Option<&[f64]> {
        self.coupling
    }

    /// The AO → atom map of the exchange stage.
    pub(crate) fn ao_atom(&self) -> Option<&[usize]> {
        self.exchange.map(|inputs| inputs.ao_atom.as_slice())
    }
}

impl<'a> FrozenContext<'a> {
    /// The production metric `S(t)` over a seeded geometry (the raw overlap
    /// plus the constant diagonal shift `integrals::cycle_build` adds).
    ///
    /// # Errors
    /// Anything the seeded builder returns.
    pub(crate) fn metric_jet<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
    ) -> Result<JetMat<Jet<D, O, N>>> {
        let mut overlap =
            jet_square_matrix(&self.seed, geometry, MatrixKind::RawOverlap, self.nao)?;
        if self.overlap_shift != 0.0 {
            let shift = Jet::<D, O, N>::constant(self.overlap_shift);
            for (i, row) in overlap.iter_mut().enumerate() {
                row[i] += shift;
            }
        }
        Ok(overlap)
    }

    /// The spin-flip kernel frame (MRSF the ROKS/MRSF Hessians) at a Jet-valued TOTAL reference
    /// density and a seeded geometry: `S(t)` with the production diagonal
    /// shift, the exchange kernels `(γ, κ, λ(q), ri(q))` of the reference's
    /// Mulliken shell charges `q(t)`, and the spin coupling of an open-shell
    /// context.
    ///
    /// # Errors
    /// A shape mismatch; anything the seeded builders return.
    pub(crate) fn spin_flip_frame<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        total_density: &JetMat<Jet<D, O, N>>,
    ) -> Result<SpinFlipJetFrame<'_, D, O, N>> {
        if total_density.len() != self.nao {
            return Err(invalid(format!(
                "the spin-flip frame's reference density must be {nao}x{nao}",
                nao = self.nao
            )));
        }
        let potential = self.potential;
        let overlap = self.metric_jet(geometry)?;
        let q_shell = mulliken_shell_charges_jet(
            &overlap,
            total_density,
            &potential.ao_shell,
            &potential.reference_shell_populations,
        );
        let kernels = match self.exchange.as_ref() {
            Some(exchange) => Some(exchange_kernels_jet(self, exchange, geometry, &q_shell)?),
            None => None,
        };
        Ok(SpinFlipJetFrame {
            overlap,
            kernels,
            exchange: self.exchange.as_ref(),
            coupling: self.spin.as_ref().and_then(|spin| spin.coupling.as_deref()),
            ao_shell: &potential.ao_shell,
            nshell: potential.reference_shell_populations.len(),
        })
    }
}

// ---------------------------------------------------------------------------
// AES: the moments at fixed P and the bilinear completion
// ---------------------------------------------------------------------------

struct JetMoments<J> {
    charges: Vec<J>,
    dipoles: Vec<[J; 3]>,
    quadrupoles: Vec<[[J; 3]; 3]>,
}

/// `Σ_{row,col} P-weight · block[row][col]`
/// (`contract_shell_pair_block_with_density`).
fn contract_block_with_density<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &JetMat<Jet<D, O, N>>,
    same_shell: bool,
    block: &JetMat<Jet<GD, GO, GN>>,
) -> Jet<D, O, N> {
    let mut value = Jet::<D, O, N>::constant(0.0);
    for row in 0..left.ao_count {
        let ao_row = left.ao_offset + row;
        for col in 0..right.ao_count {
            let ao_col = right.ao_offset + col;
            let weight = if same_shell {
                density[ao_row][ao_col]
            } else {
                density[ao_row][ao_col] + density[ao_col][ao_row]
            };
            value += promote::<GD, GO, GN, D, O, N>(&block[row][col]) * weight;
        }
    }
    value
}

/// The powers of [`aes_moment_blocks_jet`]: the overlap, then
/// `AES_MOMENT_POWERS` in their order.
const AES_MOMENT_POWERS_WITH_OVERLAP: [[usize; 3]; 1 + AES_MOMENT_POWERS.len()] = {
    let mut powers = [[0; 3]; 1 + AES_MOMENT_POWERS.len()];
    let mut k = 0;
    while k < AES_MOMENT_POWERS.len() {
        powers[1 + k] = AES_MOMENT_POWERS[k];
        k += 1;
    }
    powers
};

/// The spherical blocks `⟨μ|(r − o)^n|ν⟩` of one shell pair at one right
/// centre and one gauge origin: the overlap and the nine AES moments
/// ([`AES_MOMENT_POWERS_WITH_OVERLAP`]).
fn aes_moment_blocks_jet<const D: usize, const O: usize, const N: usize>(
    left: &ShellBasis,
    right: &ShellBasis,
    left_shell: &ShellFunctions<'_, Jet<D, O, N>>,
    right_center: [Jet<D, O, N>; 3],
    right_coefficients: &[Jet<D, O, N>],
    origin: [Jet<D, O, N>; 3],
) -> Result<Vec<JetMat<Jet<D, O, N>>>> {
    let right_exponents = constant_exponents(&right.exponents);
    let right_shell = ShellFunctions {
        angular_momentum: right.angular_momentum,
        center: right_center,
        exponents: &right_exponents,
        coefficients: right_coefficients,
    };
    // The ten powers from the shell-pair kernel (design §12 PERF): every
    // Cartesian block is bit-identical to its per-function, single-power
    // build (`formula::overlap::moment_blocks_shells`).
    let carts =
        moment_blocks_shells(left_shell, &right_shell, origin, &AES_MOMENT_POWERS_WITH_OVERLAP)?;
    let mut blocks = Vec::with_capacity(AES_MOMENT_POWERS_WITH_OVERLAP.len());
    for cart in &carts {
        blocks.push(spherical_block(
            cart,
            left.angular_momentum,
            right.angular_momentum,
        )?);
    }
    Ok(blocks)
}

/// The nine AES moments about `o − d` from the overlap and the moments about
/// `o` (`blocks`, in the order of [`AES_MOMENT_POWERS_WITH_OVERLAP`]). With
/// `x' = x + d` the identities are exact polynomials,
///
/// ```text
///   ⟨x'_a⟩      = ⟨x_a⟩ + d_a S
///   ⟨x'_a x'_b⟩ = ⟨x_a x_b⟩ + d_a ⟨x_b⟩ + d_b ⟨x_a⟩ + d_a d_b S
/// ```
///
/// so a second gauge origin of a shell pair costs a few products per element
/// instead of a second pass over the primitives.
fn moved_moment_blocks<const D: usize, const O: usize, const N: usize>(
    blocks: &[JetMat<Jet<D, O, N>>],
    d: [Jet<D, O, N>; 3],
) -> Vec<JetMat<Jet<D, O, N>>> {
    let products = AES_QUAD_ROWCOL.map(|(a, b)| d[a] * d[b]);
    let mut moved = blocks[1..].to_vec();
    for (row, overlaps) in blocks[0].iter().enumerate() {
        for (col, &overlap) in overlaps.iter().enumerate() {
            let first: [Jet<D, O, N>; 3] = std::array::from_fn(|axis| blocks[1 + axis][row][col]);
            for axis in 0..3 {
                moved[axis][row][col] += d[axis] * overlap;
            }
            for (k, &(a, b)) in AES_QUAD_ROWCOL.iter().enumerate() {
                moved[3 + k][row][col] +=
                    d[a] * first[b] + d[b] * first[a] + products[k] * overlap;
            }
        }
    }
    moved
}

fn add_blocks<const D: usize, const O: usize, const N: usize>(
    sum: &mut [JetMat<Jet<D, O, N>>],
    blocks: &[JetMat<Jet<D, O, N>>],
) {
    for (total, block) in sum.iter_mut().zip(blocks.iter()) {
        for (t_row, b_row) in total.iter_mut().zip(block.iter()) {
            for (slot, value) in t_row.iter_mut().zip(b_row.iter()) {
                *slot += *value;
            }
        }
    }
}

/// One shell pair's gauge-summed AES moment blocks (`aes_moments_jet`): the
/// same-atom gauge average, or the left- and right-gauge sums of an offsite
/// pair.
enum PairMomentBlocks<J> {
    SameAtom(Vec<JetMat<J>>),
    Offsite(Vec<JetMat<J>>, Vec<JetMat<J>>),
}

/// The AO-pair factors of the frozen functional, functions of the geometry
/// alone and summed over the lattice images. They are most of the cost of one
/// evaluation in a cell. One set on several directions serves every
/// evaluation on a selection of them ([`Self::along`]).
pub(crate) struct FrozenBlocks<J> {
    overlap: JetMat<J>,
    h0: Option<JetMat<J>>,
    projector: Option<JetMat<J>>,
    anisotropy: Option<JetMat<J>>,
    /// Shell pairs in the order of [`moment_shell_pairs`].
    moments: Option<Vec<PairMomentBlocks<J>>>,
}

impl<const AD: usize, const AO: usize, const AN: usize> FrozenBlocks<Jet<AD, AO, AN>> {
    /// The factors on `D` variables of which variable `k` moves the geometry
    /// along direction `directions[k]` of this set. A direction may be taken
    /// twice.
    pub(crate) fn along<const D: usize, const O: usize, const N: usize>(
        &self,
        directions: [usize; D],
    ) -> FrozenBlocks<Jet<D, O, N>> {
        const { assert!(O <= AO, "a selection keeps at most the order of its source") };
        // `f(x)` at `x_v = Σ_{k: directions[k] = v} y_k`.
        let factorial = |n: u8| (1..=n).map(f64::from).product::<f64>();
        let slots: Vec<(usize, f64)> = Jet::<D, O, N>::MULTI_INDEX
            .iter()
            .map(|index| {
                let mut source = [0u8; AD];
                let mut weight = 1.0;
                for (&direction, &power) in directions.iter().zip(index) {
                    source[direction] += power;
                    weight /= factorial(power);
                }
                weight *= source.iter().map(|&n| factorial(n)).product::<f64>();
                let slot = Jet::<AD, AO, AN>::index_of(&source)
                    .expect("a selected multi-index has at most the order of the source");
                (slot, weight)
            })
            .collect();
        let matrix = |m: &JetMat<Jet<AD, AO, AN>>| -> JetMat<Jet<D, O, N>> {
            m.iter()
                .map(|row| {
                    row.iter()
                        .map(|x| {
                            let mut coefficients = [0.0; N];
                            for (value, &(slot, weight)) in coefficients.iter_mut().zip(&slots) {
                                *value = weight * x.taylor_coefficients()[slot];
                            }
                            Jet::from_taylor(coefficients)
                        })
                        .collect()
                })
                .collect()
        };
        let set = |blocks: &Vec<JetMat<Jet<AD, AO, AN>>>| blocks.iter().map(matrix).collect();
        FrozenBlocks {
            overlap: matrix(&self.overlap),
            h0: self.h0.as_ref().map(matrix),
            projector: self.projector.as_ref().map(matrix),
            anisotropy: self.anisotropy.as_ref().map(matrix),
            moments: self.moments.as_ref().map(|pairs| {
                pairs
                    .iter()
                    .map(|pair| match pair {
                        PairMomentBlocks::SameAtom(blocks) => {
                            PairMomentBlocks::SameAtom(set(blocks))
                        }
                        PairMomentBlocks::Offsite(left, right) => {
                            PairMomentBlocks::Offsite(set(left), set(right))
                        }
                    })
                    .collect()
            }),
        }
    }
}

/// The shell pairs `left ≤ right` whose moment blocks the AES reads.
fn moment_shell_pairs(shells: usize) -> Vec<(usize, usize)> {
    (0..shells)
        .flat_map(|left| (left..shells).map(move |right| (left, right)))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn accumulate_moments<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &JetMat<Jet<D, O, N>>,
    same_shell: bool,
    target_atom: usize,
    blocks: &[JetMat<Jet<GD, GO, GN>>],
    partition_weight: f64,
    dipoles: &mut [[Jet<D, O, N>; 3]],
    second_moments: &mut [[[Jet<D, O, N>; 3]; 3]],
) {
    let signed_weight = -partition_weight;
    for axis in 0..3 {
        dipoles[target_atom][axis] +=
            contract_block_with_density(left, right, density, same_shell, &blocks[axis])
                * signed_weight;
    }
    for (k, (row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
        let value = contract_block_with_density(left, right, density, same_shell, &blocks[3 + k])
            * signed_weight;
        second_moments[target_atom][*row][*col] += value;
        if row != col {
            second_moments[target_atom][*col][*row] += value;
        }
    }
}

/// The gauge-summed AES moment blocks of the shell pairs `pairs`: pure
/// functions of each pair, built in parallel (design §12 PERF).
fn aes_pair_moments<const GD: usize, const GO: usize, const GN: usize>(
    seed: &CartesianOverlapSeed,
    inputs: &AesInputs,
    geometry: &SeededGeometry<Jet<GD, GO, GN>>,
    pairs: &[(usize, usize)],
) -> Result<Vec<PairMomentBlocks<Jet<GD, GO, GN>>>> {
    let shells = seed.shells();
    let cutoff = inputs.moment_cutoff;
    let statics = seed.static_blocks();
    let shell_exponents: Vec<Vec<Jet<GD, GO, GN>>> = shells
        .iter()
        .map(|shell| constant_exponents(&shell.exponents))
        .collect();
    let shell_functions: Vec<ShellFunctions<'_, Jet<GD, GO, GN>>> = shells
        .iter()
        .enumerate()
        .map(|(s, shell)| ShellFunctions {
            angular_momentum: shell.angular_momentum,
            center: geometry.positions[shell.atom_index],
            exponents: &shell_exponents[s],
            coefficients: &geometry.coefficients[s].raw,
        })
        .collect();
    let pair_blocks = |left_index: usize,
                       right_index: usize|
     -> Result<PairMomentBlocks<Jet<GD, GO, GN>>> {
        let left = &shells[left_index];
        let right = &shells[right_index];
        let center_left = geometry.positions[left.atom_index];
        let center_right_home = geometry.positions[right.atom_index];
        let right_coefficients = &geometry.coefficients[right_index].raw;
        let image_blocks = |image: &LatticeImage| -> Result<(
                Vec<JetMat<Jet<GD, GO, GN>>>,
                Vec<JetMat<Jet<GD, GO, GN>>>,
            )> {
                let t = translation_of(geometry, image)?;
                let shifted = [
                    center_right_home[0] + t[0],
                    center_right_home[1] + t[1],
                    center_right_home[2] + t[2],
                ];
                // A molecule's pair whose centres no direction moves: the
                // stored unit-coefficient moments about either centre
                // (`jet::static_blocks`), the AES powers `1..10`.
                if image.is_home()
                    && let Some(statics) = statics
                    && is_static_center(&center_left)
                    && is_static_center(&shifted)
                {
                    let pair = statics.pair(left_index, right_index);
                    let left_coefficients = &geometry.coefficients[left_index].raw;
                    if let (Some(image_left), Some(image_right)) = (
                        pair.raw_moments(0, 1..STATIC_MOMENT_POWERS, left_coefficients, right_coefficients),
                        pair.raw_moments(1, 1..STATIC_MOMENT_POWERS, left_coefficients, right_coefficients),
                    ) {
                        return Ok((image_left, image_right));
                    }
                }
                let mut about_left = aes_moment_blocks_jet(
                    left,
                    right,
                    &shell_functions[left_index],
                    shifted,
                    right_coefficients,
                    center_left,
                )?;
                // `r − R = (r − L) + (L − R)`.
                let image_right = moved_moment_blocks(
                    &about_left,
                    std::array::from_fn(|axis| center_left[axis] - shifted[axis]),
                );
                about_left.remove(0);
                Ok((about_left, image_right))
            };
        let mut left_gauge_sum: Option<Vec<JetMat<Jet<GD, GO, GN>>>> = None;
        let mut right_gauge_sum: Option<Vec<JetMat<Jet<GD, GO, GN>>>> = None;
        let mut nearest: Option<&LatticeImage> = None;
        let mut nearest_separation = f64::INFINITY;
        for image in &inputs.moment_images {
            let t = image.translation;
            let separation: f64 = (0..3)
                .map(|axis| {
                    let d = left.center[axis] - (right.center[axis] + t[axis]);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            if separation < nearest_separation {
                nearest_separation = separation;
                nearest = Some(image);
            }
            if separation > cutoff
                || shell_pair_overlap_negligible(
                    left,
                    right,
                    separation * separation,
                    AES_SCREEN_LN_TOL,
                )
            {
                continue;
            }
            let (image_left, image_right) = image_blocks(image)?;
            match left_gauge_sum.as_mut() {
                Some(sum) => add_blocks(sum, &image_left),
                None => left_gauge_sum = Some(image_left),
            }
            match right_gauge_sum.as_mut() {
                Some(sum) => add_blocks(sum, &image_right),
                None => right_gauge_sum = Some(image_right),
            }
        }
        let (left_sum, right_sum) = match (left_gauge_sum, right_gauge_sum) {
            (Some(l), Some(r)) => (l, r),
            _ => {
                let image = nearest
                    .ok_or_else(|| invalid("AES moment blocks: empty image set".to_string()))?;
                image_blocks(image)?
            }
        };
        Ok(if left.atom_index == right.atom_index {
            let mut averaged = left_sum;
            add_blocks(&mut averaged, &right_sum);
            for block in averaged.iter_mut() {
                for row in block.iter_mut() {
                    for value in row.iter_mut() {
                        *value *= 0.5;
                    }
                }
            }
            PairMomentBlocks::SameAtom(averaged)
        } else {
            PairMomentBlocks::Offsite(left_sum, right_sum)
        })
    };
    use rayon::prelude::*;
    pairs
        .par_iter()
        .map(|&(left_index, right_index)| pair_blocks(left_index, right_index))
        .collect()
}

/// The AES atomic multipoles `M(t) = (Q, μ, Θ)` at fixed `P` over the
/// periodic Γ-folded moment blocks (`build_aes_moment_block_cache_periodic`
/// and `build_aes_atomic_multipoles`), which are `stored` or built here a chunk
/// at a time. They are accumulated in the order of [`moment_shell_pairs`].
fn aes_moments_jet<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    seed: &CartesianOverlapSeed,
    inputs: &AesInputs,
    geometry: &SeededGeometry<Jet<GD, GO, GN>>,
    density: &JetMat<Jet<D, O, N>>,
    q_atom: &[Jet<D, O, N>],
    stored: Option<&[PairMomentBlocks<Jet<GD, GO, GN>>]>,
) -> Result<JetMoments<Jet<D, O, N>>> {
    let shells = seed.shells();
    let nat = geometry.positions.len();
    let zero = Jet::<D, O, N>::constant(0.0);
    let mut dipoles = vec![[zero; 3]; nat];
    let mut second_moments = vec![[[zero; 3]; 3]; nat];
    let pairs = moment_shell_pairs(shells.len());
    let mut accumulate = |(left_index, right_index): (usize, usize),
                          blocks: &PairMomentBlocks<Jet<GD, GO, GN>>| {
        let (left, right) = (&shells[left_index], &shells[right_index]);
        match blocks {
            PairMomentBlocks::SameAtom(averaged) => accumulate_moments(
                left,
                right,
                density,
                left_index == right_index,
                left.atom_index,
                averaged,
                1.0,
                &mut dipoles,
                &mut second_moments,
            ),
            PairMomentBlocks::Offsite(left_sum, right_sum) => {
                accumulate_moments(
                    left,
                    right,
                    density,
                    false,
                    left.atom_index,
                    left_sum,
                    0.5,
                    &mut dipoles,
                    &mut second_moments,
                );
                accumulate_moments(
                    left,
                    right,
                    density,
                    false,
                    right.atom_index,
                    right_sum,
                    0.5,
                    &mut dipoles,
                    &mut second_moments,
                );
            }
        }
    };
    match stored {
        Some(stored) => {
            if stored.len() != pairs.len() {
                return Err(invalid(format!(
                    "{} stored AES moment blocks for {} shell pairs",
                    stored.len(),
                    pairs.len()
                )));
            }
            for (&pair, blocks) in pairs.iter().zip(stored) {
                accumulate(pair, blocks);
            }
        }
        None => {
            for chunk in pairs.chunks(FROZEN_PAIR_CHUNK) {
                let built = aes_pair_moments(seed, inputs, geometry, chunk)?;
                for (&pair, blocks) in chunk.iter().zip(&built) {
                    accumulate(pair, blocks);
                }
            }
        }
    }
    let mut quadrupoles = vec![[[zero; 3]; 3]; nat];
    for atom in 0..nat {
        let trace =
            second_moments[atom][0][0] + second_moments[atom][1][1] + second_moments[atom][2][2];
        for row in 0..3 {
            for col in 0..3 {
                let mut value = second_moments[atom][row][col] * 1.5;
                if row == col {
                    value -= trace * 0.5;
                }
                quadrupoles[atom][row][col] = value;
            }
        }
        let dip_scale = if inputs.moment_dip_scale_flag {
            inputs.dipole_scales[atom]
        } else {
            1.0
        };
        for axis in 0..3 {
            dipoles[atom][axis] *= dip_scale;
        }
    }
    Ok(JetMoments {
        charges: q_atom.to_vec(),
        dipoles,
        quadrupoles,
    })
}

/// `Σ_A [V_q,A q_A + V_μ,A · μ_A + V_Θ,A : Θ_A]` — the contraction the
/// production `contract_potential_with_atomic_multipoles` takes.
fn contract_potential_f64(
    potential: &AesAtomicMultipolePotential,
    multipoles: &AesAtomicMultipoles,
) -> f64 {
    let mut value = 0.0;
    for atom in 0..potential.charge_potential.len() {
        value += potential.charge_potential[atom] * multipoles.charges[atom];
        for axis in 0..3 {
            value += potential.dipole_potential[atom][axis] * multipoles.dipoles[atom][axis];
            for other in 0..3 {
                value += potential.quadrupole_potential[atom][axis][other]
                    * multipoles.quadrupoles[atom][axis][other];
            }
        }
    }
    value
}

/// The first-order coefficient of the seeded moments in direction `d`, as an
/// `f64` multipole set carrying the base multipoles' damping / radii /
/// scales.
/// The Jet `τ^α` (Taylor coefficient 1 at the multi-index `α`, 0 elsewhere).
fn monomial_jet<const D: usize, const O: usize, const N: usize>(alpha: &[u8; D]) -> Jet<D, O, N> {
    let mut c = [0.0; N];
    let index = Jet::<D, O, N>::index_of(alpha).expect("a multi-index of this Jet");
    c[index] = 1.0;
    Jet::<D, O, N>::from_taylor(c)
}

/// The Taylor coefficient `M_α` of the Jet moments as an `f64` multipole set
/// carrying the base's damping / radii / scales (`None` when every entry of
/// the coefficient is zero — nothing to interact).
fn moment_taylor_coefficient<const D: usize, const O: usize, const N: usize>(
    moments: &JetMoments<Jet<D, O, N>>,
    base: &AesAtomicMultipoles,
    alpha: &[u8; D],
) -> Option<AesAtomicMultipoles> {
    let nat = base.charges.len();
    let mut charges = vec![0.0; nat];
    let mut dipoles = vec![[0.0; 3]; nat];
    let mut quadrupoles = vec![[[0.0; 3]; 3]; nat];
    let mut nonzero = false;
    for atom in 0..nat {
        charges[atom] = moments.charges[atom].taylor(alpha).unwrap_or(0.0);
        nonzero |= charges[atom] != 0.0;
        for axis in 0..3 {
            dipoles[atom][axis] = moments.dipoles[atom][axis].taylor(alpha).unwrap_or(0.0);
            nonzero |= dipoles[atom][axis] != 0.0;
            for other in 0..3 {
                quadrupoles[atom][axis][other] = moments.quadrupoles[atom][axis][other]
                    .taylor(alpha)
                    .unwrap_or(0.0);
                nonzero |= quadrupoles[atom][axis][other] != 0.0;
            }
        }
    }
    if !nonzero {
        return None;
    }
    Some(AesAtomicMultipoles {
        charges,
        dipoles,
        quadrupoles,
        damping: base.damping,
        radii: base.radii.clone(),
        pair_radii: base.pair_radii.clone(),
        dipole_kernel_scale: base.dipole_kernel_scale.clone(),
    })
}

/// `E_AES(t) = ½ M(t)ᵀ T(t) M(t)` through the periodic Jet seed kernel exit at the base
/// moments, its potentials against `δM(t)`, and the bilinear completion (the
/// module docs). Also returns the identity residual
/// `|E₀ − ½ V₀·M₀|` so the caller can gate the bilinear form.
fn aes_energy_jet<
    const GD: usize,
    const GO: usize,
    const GN: usize,
    const D: usize,
    const O: usize,
    const N: usize,
>(
    seed: &CartesianOverlapSeed,
    inputs: &AesInputs,
    geometry: &SeededGeometry<Jet<GD, GO, GN>>,
    density: &JetMat<Jet<D, O, N>>,
    q_atom: &[Jet<D, O, N>],
    phase: ReciprocalPhase,
    stored: Option<&[PairMomentBlocks<Jet<GD, GO, GN>>]>,
) -> Result<(Jet<D, O, N>, f64)> {
    let nat = geometry.positions.len();
    let moments = {
        let _moments = crate::profiler::profile_scope("frozen.aes.moments");
        aes_moments_jet(seed, inputs, geometry, density, q_atom, stored)?
    };
    let _interactions = crate::profiler::profile_scope("frozen.aes.interactions");
    // The base multipoles: the seeded moments' VALUES, with the converged
    // damping / radii and the dipole-kernel scale S_mu(CN) of the seed's own
    // cn_h0 (which is what `aes_interaction` checks against its seeded chain).
    let mut base = inputs.base.clone();
    for atom in 0..nat {
        base.charges[atom] = moments.charges[atom].value();
        for axis in 0..3 {
            base.dipoles[atom][axis] = moments.dipoles[atom][axis].value();
            for other in 0..3 {
                base.quadrupoles[atom][axis][other] =
                    moments.quadrupoles[atom][axis][other].value();
            }
        }
    }
    let scales: Vec<f64> = inputs
        .dipole_scales
        .iter()
        .zip(geometry.cn_h0.iter())
        .map(|(&scale, c)| 1.0 + scale * ((c.value() + 1.0e-12).sqrt() - 1.0e-6))
        .collect();
    if crate::diagnostics::flag("DIAG_AES_NO_SMU") {
        base.dipole_kernel_scale = Some(vec![1.0; nat]);
    } else {
        base.dipole_kernel_scale = Some(scales);
    }
    // E(t) = ½ M(t)ᵀ T(t) M(t) with a SYMMETRIC T: the potential T·M is the
    // moment derivative of this quadratic form. Split the Taylor coefficients
    // of the moments at half the Jet order, M = L + H with L the coefficients
    // |α| ≤ O/2. H·T·H starts above the order the Jet carries, so
    //
    //   E = ½ L·(T L) + H·(T L) = (½ L + H)·V,   V = T(t)·L(t),
    //
    // and only the sets of L need an interaction: 1 + D of them instead of
    // all N at orders 2 and 3. V is the sum over the coefficients of L of
    // τ^α·(T(t)·M_α), one Jet-geometry interaction per set, exact at every
    // order the Jet carries. The base coefficient (α = 0) is the first set.
    //
    // design §12 PERF: every set shares the seeded geometry, so the sets are
    // interacted in ONE call that builds the geometry-only kernels (the Ewald
    // lattice sums above all) once; each set's potential is bit-identical to
    // its own `aes_interaction`, and they are accumulated below in the order
    // the per-coefficient loop used.
    let is_low = |alpha: &[u8; D]| {
        2 * alpha.iter().map(|&power| usize::from(power)).sum::<usize>() <= O
    };
    let coefficients: Vec<(usize, AesAtomicMultipoles)> = Jet::<D, O, N>::MULTI_INDEX
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, alpha)| is_low(alpha))
        .filter_map(|(k, alpha)| moment_taylor_coefficient(&moments, &base, alpha).map(|c| (k, c)))
        .collect();
    let mut sets: Vec<&AesAtomicMultipoles> = Vec::with_capacity(1 + coefficients.len());
    sets.push(&base);
    sets.extend(coefficients.iter().map(|(_, coefficient)| coefficient));
    let mut interactions =
        aes_interactions::<GD, GO, GN>(geometry, &sets, Some(&inputs.dipole_scales), false, phase)?
            .into_iter();
    let kernel = interactions
        .next()
        .ok_or_else(|| invalid("the AES interaction returned no base potential".to_string()))?;
    // The bilinear identity E₀ = ½ V₀·M₀ on the base potentials.
    let base_potential = kernel.values();
    let identity_residual =
        (base_potential.energy - 0.5 * contract_potential_f64(&base_potential, &base)).abs();
    let vector = |v: &[Jet<GD, GO, GN>; 3]| -> [Jet<D, O, N>; 3] {
        std::array::from_fn(|axis| promote(&v[axis]))
    };
    let mut potential = JetMoments {
        charges: kernel.charge_potential.iter().map(promote).collect(),
        dipoles: kernel.dipole_potential.iter().map(vector).collect(),
        quadrupoles: kernel
            .quadrupole_potential
            .iter()
            .map(|q| std::array::from_fn(|row| vector(&q[row])))
            .collect(),
    };
    if interactions.len() != coefficients.len() {
        return Err(invalid(format!(
            "the AES interaction returned {} coefficient potentials for {} sets",
            interactions.len(),
            coefficients.len()
        )));
    }
    for ((k, _), contribution) in coefficients.iter().zip(interactions) {
        let alpha = &Jet::<D, O, N>::MULTI_INDEX[*k];
        let tau = monomial_jet::<D, O, N>(alpha);
        for atom in 0..nat {
            potential.charges[atom] += tau * promote(&contribution.charge_potential[atom]);
            for axis in 0..3 {
                potential.dipoles[atom][axis] +=
                    tau * promote(&contribution.dipole_potential[atom][axis]);
                for other in 0..3 {
                    potential.quadrupoles[atom][axis][other] +=
                        tau * promote(&contribution.quadrupole_potential[atom][axis][other]);
                }
            }
        }
    }
    // ½ L + H, coefficient by coefficient.
    let weighted = |moment: &Jet<D, O, N>| -> Jet<D, O, N> {
        let mut c = *moment.taylor_coefficients();
        for (value, alpha) in c.iter_mut().zip(Jet::<D, O, N>::MULTI_INDEX.iter()) {
            if is_low(alpha) {
                *value *= 0.5;
            }
        }
        Jet::from_taylor(c)
    };
    let mut energy = Jet::<D, O, N>::constant(0.0);
    for atom in 0..nat {
        energy += weighted(&moments.charges[atom]) * potential.charges[atom];
        for axis in 0..3 {
            energy += weighted(&moments.dipoles[atom][axis]) * potential.dipoles[atom][axis];
            for other in 0..3 {
                energy += weighted(&moments.quadrupoles[atom][axis][other])
                    * potential.quadrupoles[atom][axis][other];
            }
        }
    }
    Ok((energy, identity_residual))
}

// ---------------------------------------------------------------------------
// H0 anisotropy
// ---------------------------------------------------------------------------

/// Analytic Cartesian AES Hessian at fixed total density, including periodic
/// moment gauges, Ewald interactions and the CN-dependent dipole scale.
/// Six Taylor variables carry two atoms' Cartesian directions at once; no
/// displaced geometry, SCF solve or finite-difference step enters this path.
pub(crate) fn aes_cartesian_hessian_jet(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    multipoles: &AesAtomicMultipoles,
) -> Result<Matrix> {
    let _profile = crate::profiler::profile_scope("hessian.periodic.aes_jet");
    let seed = CartesianOverlapSeed::build(calculator.parameters(), molecule, options)?;
    let shells = seed.shells();
    let nat = molecule.len();
    let nao = density.nrows();
    let ao_shell = crate::integrals::build_ao_shell_map(shells);
    let shell_atoms: Vec<usize> = shells.iter().map(|s| s.atom_index).collect();
    let reference: Vec<f64> = shells.iter().map(|s| s.reference_occupation).collect();
    let params = build_aes_multipole_parameters(
        molecule,
        &calculator
            .parameters()
            .gxtb_with_shifts(options.nn_shift_view()),
    )?;
    let moment_cutoff = crate::integrals::aes_moment_image_cutoff(shells);
    let inputs = AesInputs {
        base: multipoles.clone(),
        dipole_scales: params.dipole_scales,
        moment_cutoff,
        moment_images: images_or_home(molecule.cell(), moment_cutoff, |c| {
            pair_margin(c, molecule.atoms())
        })?,
        moment_dip_scale_flag: crate::diagnostics::flag("DIAG_AES_MOMENT_DIPSCALE"),
    };
    let density = jet_constant_matrix::<6, 2, 28>(density);
    let mut hessian = Matrix::zeros(3 * nat, 3 * nat);
    for atom_a in 0..nat {
        for atom_b in atom_a..nat {
            let directions = [atom_a, atom_b]
                .into_iter()
                .flat_map(|atom| {
                    (0..3).map(move |axis| {
                        let mut tangent = vec![[0.0; 3]; nat];
                        tangent[atom][axis] = 1.0;
                        Direction::Cartesian(tangent)
                    })
                })
                .collect();
            let geometry = seed.seed::<6, 2, 28>(&JetDirections::new(directions, 2)?)?;
            let mut overlap = jet_square_matrix(&seed, &geometry, MatrixKind::RawOverlap, nao)?;
            for (i, row) in overlap.iter_mut().enumerate() {
                row[i] += Jet::<6, 2, 28>::constant(options.overlap_diagonal_shift);
            }
            let q_shell = mulliken_shell_charges_jet(&overlap, &density, &ao_shell, &reference);
            let q_atom = atom_sums_jet(&q_shell, &shell_atoms, nat);
            let (energy, residual) = aes_energy_jet(
                &seed,
                &inputs,
                &geometry,
                &density,
                &q_atom,
                ReciprocalPhase::General,
                None,
            )?;
            if !(residual <= 1e-10 * energy.value().abs().max(1e-6)) {
                return Err(invalid(format!(
                    "AES Hessian bilinear identity residual {residual:e}"
                )));
            }
            for a in 0..3 {
                for b in 0..3 {
                    let mut alpha = [0u8; 6];
                    alpha[a] = 1;
                    alpha[3 + b] = 1;
                    let value = energy.derivative(&alpha).ok_or_else(|| {
                        invalid("AES Hessian: missing second-order Taylor coefficient".to_string())
                    })?;
                    hessian[(3 * atom_a + a, 3 * atom_b + b)] = value;
                    hessian[(3 * atom_b + b, 3 * atom_a + a)] = value;
                }
            }
        }
    }
    Ok(hessian)
}

/// The per-atom anisotropy fields `F_A(t)` (`build_h0_anisotropy_atom_fields`,
/// periodic branch).
fn aniso_fields_jet<const D: usize, const O: usize, const N: usize>(
    inputs: &AnisoInputs,
    geometry: &SeededGeometry<Jet<D, O, N>>,
) -> Result<Vec<[Jet<D, O, N>; 3]>> {
    let nat = geometry.positions.len();
    let positions = &geometry.positions;
    let zero = Jet::<D, O, N>::constant(0.0);
    let mut fields = vec![[zero; 3]; nat];
    for image in &inputs.field_images {
        let t = translation_of(geometry, image)?;
        for center in 0..nat {
            for source in 0..nat {
                if image.is_home() && center == source {
                    continue;
                }
                let displacement = [
                    positions[center][0] - positions[source][0] + t[0],
                    positions[center][1] - positions[source][1] + t[1],
                    positions[center][2] - positions[source][2] + t[2],
                ];
                let r2 = displacement[0] * displacement[0]
                    + displacement[1] * displacement[1]
                    + displacement[2] * displacement[2];
                if r2.value() <= 1.0e-24 || r2.value().sqrt() > inputs.field_cutoff {
                    continue;
                }
                let distance = r2.sqrt();
                let argument =
                    (distance - inputs.reference_distances[(center, source)]) * -inputs.alpha;
                let damping = (argument.erf() + 1.0) * 0.5;
                let prefactor = damping * inputs.dipole_scales[(center, source)];
                for axis in 0..3 {
                    fields[center][axis] -= prefactor * displacement[axis];
                }
            }
        }
    }
    Ok(fields)
}

/// `H_aniso(t)`: the Γ fold of `build_generated_h0_anisotropy` over Jet
/// moment blocks (the 10 `H0_MULTIPOLE_POWERS`) and the Jet fields, as the
/// full symmetric AO matrix (the frozen Fock Hessian Jet: the frozen-kernel Jet reads its Taylor
/// slices; the frozen functional traces it with `P`).
pub(crate) fn aniso_matrix_jet<const D: usize, const O: usize, const N: usize>(
    seed: &CartesianOverlapSeed,
    inputs: &AnisoInputs,
    geometry: &SeededGeometry<Jet<D, O, N>>,
    nao: usize,
) -> Result<JetMat<Jet<D, O, N>>> {
    let shells = seed.shells();
    let mut out = jet_zeros::<D, O, N>(nao, nao);
    let fields = aniso_fields_jet(inputs, geometry)?;
    let statics = seed.static_blocks();
    let shell_exponents: Vec<Vec<Jet<D, O, N>>> = shells
        .iter()
        .map(|shell| constant_exponents(&shell.exponents))
        .collect();
    let shell_functions: Vec<ShellFunctions<'_, Jet<D, O, N>>> = shells
        .iter()
        .enumerate()
        .map(|(s, shell)| ShellFunctions {
            angular_momentum: shell.angular_momentum,
            center: geometry.positions[shell.atom_index],
            exponents: &shell_exponents[s],
            coefficients: &geometry.coefficients[s].raw,
        })
        .collect();
    let powers = &crate::formula::H0_MULTIPOLE_POWERS;
    // One shell pair's image-summed block. Every entry of `out` belongs to
    // exactly ONE shell pair (a pair writes its block and, off the diagonal,
    // its transpose), so accumulating a pair's images into its own block
    // from zero — in image order — and placing it gives every entry the
    // serial `out[..] += block` sequence; the pairs are built in parallel a
    // chunk at a time (design §12 PERF).
    let pair_block = |left_index: usize, right_index: usize| -> Result<JetMat<Jet<D, O, N>>> {
        let left = &shells[left_index];
        let right = &shells[right_index];
        let same_atom = left.atom_index == right.atom_index;
        let origin = geometry.positions[left.atom_index];
        let right_coefficients = &geometry.coefficients[right_index].raw;
        let mut pair_sum = jet_zeros::<D, O, N>(left.ao_count, right.ao_count);
        for image in &inputs.pair_images {
            let t_f64 = image.translation;
            let block: JetMat<Jet<D, O, N>> = if image.is_home() && same_atom {
                // Onsite: −F_center · D (raw dipole blocks at the home centre).
                let right_functions = ShellFunctions {
                    angular_momentum: right.angular_momentum,
                    center: geometry.positions[right.atom_index],
                    exponents: &shell_exponents[right_index],
                    coefficients: right_coefficients,
                };
                // The three dipole powers: the stored fixed-centre moments
                // about the left centre when no direction moves the pair,
                // else the shell-pair kernel (each block bit-identical to its
                // per-function single-power build).
                let stored = statics
                    .filter(|_| {
                        is_static_center(&origin) && is_static_center(&right_functions.center)
                    })
                    .and_then(|statics| {
                        statics.pair(left_index, right_index).raw_moments(
                            0,
                            1..4,
                            &geometry.coefficients[left_index].raw,
                            right_coefficients,
                        )
                    });
                let dipole = match stored {
                    Some(dipole) => dipole,
                    None => {
                        let carts = moment_blocks_shells(
                            &shell_functions[left_index],
                            &right_functions,
                            origin,
                            &powers[1..4],
                        )?;
                        let mut dipole = Vec::with_capacity(3);
                        for cart in &carts {
                            dipole.push(spherical_block(
                                cart,
                                left.angular_momentum,
                                right.angular_momentum,
                            )?);
                        }
                        dipole
                    }
                };
                let field = fields[left.atom_index];
                let mut block = jet_zeros::<D, O, N>(left.ao_count, right.ao_count);
                for axis in 0..3 {
                    for (b_row, d_row) in block.iter_mut().zip(dipole[axis].iter()) {
                        for (slot, value) in b_row.iter_mut().zip(d_row.iter()) {
                            *slot += *value * (-field[axis]);
                        }
                    }
                }
                block
            } else {
                let separation: f64 = (0..3)
                    .map(|axis| {
                        let d = left.center[axis] - (right.center[axis] + t_f64[axis]);
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                if separation > H0_ANISOTROPY_IMAGE_CUTOFF {
                    continue;
                }
                let t = translation_of(geometry, image)?;
                let shifted_center = [
                    geometry.positions[right.atom_index][0] + t[0],
                    geometry.positions[right.atom_index][1] + t[1],
                    geometry.positions[right.atom_index][2] + t[2],
                ];
                let right_functions = ShellFunctions {
                    angular_momentum: right.angular_momentum,
                    center: shifted_center,
                    exponents: &shell_exponents[right_index],
                    coefficients: right_coefficients,
                };
                // The overlap power and the three dipole powers: stored for a
                // fixed-centre home pair, else from the shell-pair kernel
                // (each block bit-identical to its per-function single-power
                // build).
                let stored = statics
                    .filter(|_| {
                        image.is_home()
                            && is_static_center(&origin)
                            && is_static_center(&shifted_center)
                    })
                    .and_then(|statics| {
                        statics.pair(left_index, right_index).raw_moments(
                            0,
                            0..4,
                            &geometry.coefficients[left_index].raw,
                            right_coefficients,
                        )
                    });
                let (overlap, dipole) = match stored {
                    Some(mut blocks) => {
                        let dipole = blocks.split_off(1);
                        (blocks.remove(0), dipole)
                    }
                    None => {
                        let carts = moment_blocks_shells(
                            &shell_functions[left_index],
                            &right_functions,
                            origin,
                            &powers[0..4],
                        )?;
                        let overlap = spherical_block(
                            &carts[0],
                            left.angular_momentum,
                            right.angular_momentum,
                        )?;
                        let mut dipole = Vec::with_capacity(3);
                        for cart in &carts[1..4] {
                            dipole.push(spherical_block(
                                cart,
                                left.angular_momentum,
                                right.angular_momentum,
                            )?);
                        }
                        (overlap, dipole)
                    }
                };
                // shift = left.center − shifted right centre; the shifted
                // dipole `D + S·shift` (h0_shift_operator, dipole part).
                let shift = [
                    origin[0] - shifted_center[0],
                    origin[1] - shifted_center[1],
                    origin[2] - shifted_center[2],
                ];
                let field_left = fields[left.atom_index];
                let field_right = fields[right.atom_index];
                let mut block = jet_zeros::<D, O, N>(left.ao_count, right.ao_count);
                for i in 0..left.ao_count {
                    for j in 0..right.ao_count {
                        let mut value = Jet::<D, O, N>::constant(0.0);
                        for axis in 0..3 {
                            let shifted_dipole = dipole[axis][i][j] + overlap[i][j] * shift[axis];
                            value += field_right[axis] * shifted_dipole
                                + field_left[axis] * dipole[axis][i][j];
                        }
                        block[i][j] = value * -0.5;
                    }
                }
                block
            };
            for (sum_row, block_row) in pair_sum.iter_mut().zip(block.iter()) {
                for (slot, value) in sum_row.iter_mut().zip(block_row.iter()) {
                    *slot += *value;
                }
            }
        }
        Ok(pair_sum)
    };
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left| (left..shells.len()).map(move |right| (left, right)))
        .collect();
    for chunk in pairs.chunks(FROZEN_PAIR_CHUNK) {
        use rayon::prelude::*;
        let built: Vec<Result<JetMat<Jet<D, O, N>>>> = chunk
            .par_iter()
            .map(|&(left_index, right_index)| pair_block(left_index, right_index))
            .collect();
        for (&(left_index, right_index), block) in chunk.iter().zip(built) {
            let block = block?;
            let (left, right) = (&shells[left_index], &shells[right_index]);
            // `add_symmetric_block`: a same-offset pair places its block
            // once, a different pair the block AND its transpose.
            for i in 0..left.ao_count {
                for j in 0..right.ao_count {
                    let row = left.ao_offset + i;
                    let col = right.ao_offset + j;
                    out[row][col] = block[i][j];
                    if left.ao_offset != right.ao_offset {
                        out[col][row] = block[i][j];
                    }
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The frozen functional on one seed
// ---------------------------------------------------------------------------

impl<'a> FrozenContext<'a> {
    /// Evaluate every active sector on `geometry` (the module docs table).
    pub(crate) fn frozen_energy<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        phase: ReciprocalPhase,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        let density = jet_constant_matrix::<D, O, N>(self.density);
        self.frozen_energy_full(geometry, &density, None, phase)
    }

    /// [`Self::frozen_energy`] over a JET-VALUED density `P(s) = P + Σ s_k X_k`
    /// (the generic frozen-energy engine part 4, the energy-level Taylor-mode functional of design §4b):
    /// the Jet variables may be geometry directions (through `geometry`),
    /// density directions (through `density`), or both, and the mixed
    /// coefficients are the density-differentiated frozen objects —
    /// `(1_a, 1_s)` is `Tr(X F^{(a)}_frozen)`, `(1_a, 1_s, 1_u)` is
    /// `⟨X, F^{(a)}_P[Y]⟩`, `(0, 1_s, 1_u)` is the kernel `⟨X, K[Y]⟩`, and
    /// `(1_a, 1_b, 1_s, 1_u)` the excited-state Hessian leg `⟨X, ∂²K/∂R_a∂R_b[Y]⟩`. The
    /// constraint leg `−Tr[W S(t)]` does not read the density (W is the
    /// converged energy-weighted density, held fixed). The value slot of the
    /// density must be the converged `P` (not checked here: a caller that
    /// evaluates the functional at another density gets that functional).
    pub(crate) fn frozen_energy_with_density<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        density: &JetMat<Jet<D, O, N>>,
        phase: ReciprocalPhase,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        if self.spin.is_some() {
            return Err(invalid(
                "the frozen functional of an open-shell state takes PER-SPIN density directions \
                 (`on_seed_with_spin_densities`); a total-density direction does not say how it \
                 splits between the spins"
                    .to_string(),
            ));
        }
        self.frozen_energy_full(geometry, density, None, phase)
    }

    /// The functional over a TOTAL density Jet and, on an open-shell
    /// reference, the per-spin density Jets it is the sum of (`None` uses the
    /// converged per-spin densities as constants). The two must be
    /// consistent: every total-density sector reads `density`, the exchange
    /// and spin sectors read the pair.
    fn frozen_energy_full<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        density: &JetMat<Jet<D, O, N>>,
        spin_densities: Option<(&JetMat<Jet<D, O, N>>, &JetMat<Jet<D, O, N>>)>,
        phase: ReciprocalPhase,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        self.frozen_energy_selected(geometry, density, spin_densities, phase, None)
    }

    /// Restrict a mixed parameter row to sectors that read its slot. This is
    /// a PARTIAL functional, not an energy for reporting or an SCF objective.
    /// A sector independent of the parameter has an identically zero mixed
    /// derivative, even when the path moves its geometry and spin densities.
    fn frozen_energy_selected<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        density: &JetMat<Jet<D, O, N>>,
        spin_densities: Option<(&JetMat<Jet<D, O, N>>, &JetMat<Jet<D, O, N>>)>,
        phase: ReciprocalPhase,
        parameter_class: Option<&str>,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        self.frozen_energy_staged(
            geometry,
            None,
            geometry,
            density,
            spin_densities,
            phase,
            parameter_class,
        )
    }

    /// [`Self::frozen_energy_selected`] with every geometry-only factor (the
    /// matrices, the image sums, the multipole interaction) built on `factors`,
    /// a seed of the SAME base geometry whose `GD` directions are the first
    /// `GD` of `geometry`. The densities enter each sector through a product
    /// or a pair function of the charges, so a seed carrying only the geometry
    /// orders the caller reads spares the density variables the image sums.
    ///
    /// The coefficients of geometry order `<= GO` are those of the one-seed
    /// functional; a coefficient of higher geometry order is NOT a derivative.
    fn frozen_energy_staged<
        const GD: usize,
        const GO: usize,
        const GN: usize,
        const D: usize,
        const O: usize,
        const N: usize,
    >(
        &self,
        factors: &SeededGeometry<Jet<GD, GO, GN>>,
        blocks: Option<&FrozenBlocks<Jet<GD, GO, GN>>>,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        density: &JetMat<Jet<D, O, N>>,
        spin_densities: Option<(&JetMat<Jet<D, O, N>>, &JetMat<Jet<D, O, N>>)>,
        phase: ReciprocalPhase,
        parameter_class: Option<&str>,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        let reads = |sector| match parameter_class {
            Some("h0_selfenergy" | "h0_selfenergy_cn" | "h0_kshell") => sector == "h0",
            Some("repulsion_alpha" | "repulsion_zeff") => sector == "repulsion",
            Some("acp_projector_exponent") => sector == "acp",
            Some("hubbard" | "shell_hubbard") => matches!(sector, "charge" | "exchange"),
            Some("hubbard_derivs" | "tb3_kshell") => sector == "charge",
            Some("fock_cscale") => sector == "exchange",
            Some("spin_scale") => sector == "spin",
            Some("aes_dipole_scale") => matches!(sector, "aes" | "aniso"),
            // Not a parameter: the field legs, linear in the dipole moment.
            Some("field") => sector == "field",
            // Basis/descriptor parameters can move every sector through
            // S, CN or the EEQ charges. Unknown classes keep the full route.
            _ => true,
        };
        let constant_spin;
        let spin_densities = match (spin_densities, &self.spin) {
            (Some(pair), Some(_)) => Some(pair),
            (None, Some(spin)) => {
                constant_spin = (
                    jet_constant_matrix::<D, O, N>(&spin.alpha),
                    jet_constant_matrix::<D, O, N>(&spin.beta),
                );
                Some((&constant_spin.0, &constant_spin.1))
            }
            (Some(_), None) => {
                return Err(invalid(
                    "per-spin density directions on a closed-shell frozen functional".to_string(),
                ));
            }
            (None, None) => None,
        };
        if density.len() != self.nao || density.iter().any(|row| row.len() != self.nao) {
            return Err(invalid(format!(
                "the frozen functional's Jet density must be {nao}x{nao}",
                nao = self.nao
            )));
        }
        if factors.driver_order < GO || geometry.driver_order < O {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "an order-{O} frozen functional from a geometry whose descriptor legs are \
                     seeded exactly only to order {} (a Route-A seed, design §1.4(b), carries \
                     every order)",
                    geometry.driver_order.min(factors.driver_order)
                ),
                stage: "parameter-direction frozen-Fock derivatives (design §1.4(b)/(c))"
                    .to_string(),
            });
        }
        // design §12 PERF instrumentation. One scope per FROZEN
        // EVALUATION — the object design §12 (the heavy-gate backlog) entries 1 and 2 price at 481.4 s
        // per cubic triple and 903.70 s per strain triple on a two-atom cell.
        // Its own `frozen.jet_matrix*` children say how much of it is the
        // per-image pair blocks.
        let _profile = crate::profiler::profile_scope("frozen.energy_full");
        let potential = self.potential;
        let moments = blocks.and_then(|blocks| blocks.moments.as_deref());
        let mut sectors = Vec::new();

        // --- S(t), H0(t), the Pulay term and the Mulliken chain. ---
        let matrix = |stored: Option<&JetMat<Jet<GD, GO, GN>>>,
                      build: &dyn Fn() -> Result<JetMat<Jet<GD, GO, GN>>>| {
            match stored {
                Some(matrix) => Ok(promote_matrix(matrix)),
                None => build().map(|matrix| promote_matrix(&matrix)),
            }
        };
        let mut overlap: JetMat<Jet<D, O, N>> = matrix(blocks.map(|blocks| &blocks.overlap), &|| {
            jet_square_matrix(&self.seed, factors, MatrixKind::RawOverlap, self.nao)
        })?;
        // The production metric, not the bare fold: `integrals::cycle_build`
        // adds `overlap_diagonal_shift·I` to the raw overlap, so `S` as every
        // production energy sees it — the Mulliken chain
        // `q_sh = q_ref − Tr_sh(P S)`, the Pulay term `−Tr[W S]`, the unified
        // exchange kernel — carries it. It is a CONSTANT: its Jet is
        // `Jet::constant`, so every derivative coefficient of `overlap` is
        // untouched and no strain derivative moves. What moves is the VALUE,
        // and it has to: without this the frozen `overlap.pulay` sector missed
        // the production `−Tr[W S]` by `shift·Tr[W] = −3.72e-8` and
        // `charge.first_onsite` missed its term by `2.39e-8`, both measured on
        // the distorted-NaCl gate below.
        if self.overlap_shift != 0.0 {
            let shift = Jet::<D, O, N>::constant(self.overlap_shift);
            for (i, row) in overlap.iter_mut().enumerate() {
                row[i] += shift;
            }
        }
        if reads("h0") {
            let h0 = matrix(blocks.and_then(|blocks| blocks.h0.as_ref()), &|| {
                jet_square_matrix(&self.seed, factors, MatrixKind::H0, self.nao)
            })?;
            sectors.push(SectorEnergy {
                name: "h0",
                energy: jet_trace_jets(density, &h0),
            });
        }
        if reads("overlap") {
            sectors.push(SectorEnergy {
                name: "overlap.pulay",
                energy: -jet_trace_product(&self.weighted, &overlap),
            });
        }
        let q_shell = mulliken_shell_charges_jet(
            &overlap,
            density,
            &potential.ao_shell,
            &potential.reference_shell_populations,
        );
        let q_atom = atom_sums_jet(&q_shell, &potential.shell_atoms, self.nat);
        if let Some(request) = self.solvation.as_ref().filter(|request| {
            reads("solvation") && crate::solvation::quadratic_jet::supported(Some(request))
        }) {
            let _sector = crate::profiler::profile_scope("frozen.sector.solvation");
            let numbers: Vec<_> = potential
                .molecule
                .atoms()
                .iter()
                .map(|a| a.atomic_number)
                .collect();
            let (energy, _) = crate::solvation::quadratic_jet::energy_potential(
                request,
                &geometry.positions,
                &numbers,
                &q_atom,
            )?;
            sectors.push(SectorEnergy {
                name: "solvation.alpb",
                energy,
            });
        }

        // --- the NN density correction: a function of the Mulliken charges
        // and moments, which S(t) and P(t) move, and of the network's
        // features, which move when the shifts follow the geometry.
        if let Some(head) = potential
            .density_head
            .as_ref()
            .filter(|_| reads("nn_density"))
        {
            let m_atom = match spin_densities {
                Some((alpha, beta)) => {
                    let populations = |density| {
                        // `0 − (0 − p) = p`: the reference occupations cancel.
                        mulliken_shell_charges_jet(
                            &overlap,
                            density,
                            &potential.ao_shell,
                            &vec![0.0; potential.reference_shell_populations.len()],
                        )
                    };
                    let shells: Vec<_> = populations(beta)
                        .into_iter()
                        .zip(populations(alpha))
                        .map(|(b, a)| b - a)
                        .collect();
                    atom_sums_jet(&shells, &potential.shell_atoms, self.nat)
                }
                None => vec![Jet::constant(0.0); self.nat],
            };
            sectors.push(SectorEnergy {
                name: "nn_density",
                energy: head.energy_jet(
                    &q_atom,
                    &m_atom,
                    geometry.parameters.density_moves.as_ref(),
                )?,
            });
        }

        // --- the uniform external field (molecular): the production term
        // `E = −F·[Σ_A q_A R_A + Σ_A μ_A]` with the field a Jet over the seed's
        // field legs on top of the converged base field. Linear in F and in
        // P; its mixed coefficients are the field Fock (`(F, s)`), the mixed
        // field-geometry frozen Fock (`(F, R)`), and the dipole's geometry
        // derivatives at fixed P. Absent, like the production term, when the
        // field is identically zero. ---
        if let Some(field) =
            external_field_jet(geometry, self.base_field).filter(|_| reads("field"))
        {
            let mut energy = Jet::<D, O, N>::constant(0.0);
            for atom in 0..self.nat {
                let r = &geometry.positions[atom];
                let projection = field[0] * r[0] + field[1] * r[1] + field[2] * r[2];
                energy += -(q_atom[atom] * projection);
            }
            if let Some(aes) = &self.aes {
                let moments =
                    aes_moments_jet(&self.seed, aes, factors, density, &q_atom, moments)?;
                for dipole in &moments.dipoles {
                    energy += -(field[0] * dipole[0] + field[1] * dipole[1] + field[2] * dipole[2]);
                }
            }
            sectors.push(SectorEnergy {
                name: "external_field",
                energy,
            });
        }

        if let Some(acp) = self.acp.as_ref().filter(|_| reads("acp")) {
            let _sector = crate::profiler::profile_scope("frozen.sector.acp");
            let b = matrix(blocks.and_then(|blocks| blocks.projector.as_ref()), &|| {
                jet_projector_matrix(&self.seed, factors, self.nao)
            })?;
            sectors.push(SectorEnergy {
                name: "acp",
                energy: acp_energy_jet(&b, acp.weights.as_deref(), density),
            });
        }
        if let Some(charge) = self.charge.as_ref().filter(|_| reads("charge")) {
            let _sector = crate::profiler::profile_scope("frozen.sector.charge");
            charge_family_jet(
                self,
                charge,
                factors,
                &q_shell,
                &q_atom,
                phase,
                &mut sectors,
            )?;
        }
        if let Some(repulsion) = self.repulsion.as_ref().filter(|_| reads("repulsion")) {
            let _sector = crate::profiler::profile_scope("frozen.sector.repulsion");
            sectors.push(SectorEnergy {
                name: "charge.repulsion",
                energy: repulsion_energy_jet(repulsion, factors, &q_atom)?,
            });
        }
        if let Some(d4) = self.d4.as_ref().filter(|_| reads("d4")) {
            let _sector = crate::profiler::profile_scope("frozen.sector.d4");
            let (scf, atm) = d4_energy_jet(d4, factors, &q_atom)?;
            sectors.push(SectorEnergy {
                name: "charge.d4",
                energy: scf,
            });
            sectors.push(SectorEnergy {
                name: "dispersion.atm",
                energy: atm,
            });
        }
        if let Some(exchange) = self.exchange.as_ref().filter(|_| reads("exchange")) {
            let _sector = crate::profiler::profile_scope("frozen.sector.exchange");
            let kernels = exchange_kernels_jet(self, exchange, geometry, &q_shell)?;
            let energy = match spin_densities {
                None => unified_exchange_energy_jet(
                    exchange,
                    &kernels,
                    &overlap,
                    density,
                    &potential.ao_shell,
                ),
                // The open-shell frozen-kernel engine: `2 Σ_σ E^R[P^σ]` with the λ kernels of the TOTAL shell
                // charges — the production `energy_and_focks` assembles
                // `−E^R[P] + 2(E^R[P^α] + E^R[P^β])` on top of the restricted
                // functional, i.e. exactly this.
                Some((alpha, beta)) => {
                    (unified_exchange_energy_jet(
                        exchange,
                        &kernels,
                        &overlap,
                        alpha,
                        &potential.ao_shell,
                    ) + unified_exchange_energy_jet(
                        exchange,
                        &kernels,
                        &overlap,
                        beta,
                        &potential.ao_shell,
                    )) * 2.0
                }
            };
            sectors.push(SectorEnergy {
                name: "exchange.direct",
                energy,
            });
        }
        // The open-shell frozen-kernel engine: the spin polarization `½ mᵀ W m` on the shell magnetization
        // `m_l = pop_l(P^α) − pop_l(P^β)` of the seeded overlap (the
        // production `spin_energy_and_fock`; quadratic in `m`, so the sign
        // convention of `m` does not reach the energy).
        if let (Some((alpha, beta)), Some(spin)) = (spin_densities, self.spin.as_ref())
            && let Some(coupling) = spin.coupling.as_ref().filter(|_| reads("spin"))
        {
            let nshell = potential.reference_shell_populations.len();
            let zero_reference = vec![0.0; nshell];
            let minus_pop_alpha =
                mulliken_shell_charges_jet(&overlap, alpha, &potential.ao_shell, &zero_reference);
            let minus_pop_beta =
                mulliken_shell_charges_jet(&overlap, beta, &potential.ao_shell, &zero_reference);
            let magnetization: Vec<Jet<D, O, N>> = minus_pop_beta
                .iter()
                .zip(minus_pop_alpha.iter())
                .map(|(&b, &a)| b - a)
                .collect();
            if coupling.len() != nshell * nshell {
                return Err(invalid(format!(
                    "the spin coupling table has {} entries for {nshell} shells",
                    coupling.len()
                )));
            }
            // `spin_scale` (the spin-scale force adjoint) is ADDITIVE on the per-atom
            // `scale_A` — the registry's declaration, NOT the convention of
            // whichever class sits nearest — and `E_spin` is LINEAR in `W`,
            // so the seeded coupling is `W + t_A·(W/scale_A)` on atom A's
            // own shell block. Exact at every Jet order.
            //
            // The seed reaches the energy ONLY through `m`, which is
            // identically zero on a closed shell; that is why this class has
            // to be gated on an OPEN shell and why a closed-shell gate would
            // match zero against zero.
            let spin_seed = geometry.parameters.atom_spin_scale.as_deref();
            if let Some(seed) = spin_seed
                && seed.len() != spin.scale_derivative.len()
            {
                return Err(invalid(format!(
                    "the `spin_scale` parameter seed carries {} entries for {} atoms",
                    seed.len(),
                    spin.scale_derivative.len()
                )));
            }
            let shell_atoms = &potential.shell_atoms;
            let mut energy = Jet::<D, O, N>::constant(0.0);
            for l in 0..nshell {
                for lp in 0..nshell {
                    let base = coupling[l * nshell + lp];
                    let half = magnetization[l] * magnetization[lp] * (0.5 * base);
                    energy += match spin_seed {
                        // Same-atom block only: `W` is built per atom, so a
                        // cross-atom entry does not carry `scale_A` and its
                        // derivative is zero rather than small.
                        Some(seed)
                            if shell_atoms[l] == shell_atoms[lp]
                                && spin.scale_derivative[shell_atoms[l]] != 0.0 =>
                        {
                            half * (seed[shell_atoms[l]] * spin.scale_derivative[shell_atoms[l]]
                                + 1.0)
                        }
                        _ => half,
                    };
                }
            }
            sectors.push(SectorEnergy {
                name: "spin",
                energy,
            });
        }
        if let Some(aes) = self.aes.as_ref().filter(|_| reads("aes")) {
            let _sector = crate::profiler::profile_scope("frozen.sector.aes");
            let (energy, residual) =
                aes_energy_jet(&self.seed, aes, factors, density, &q_atom, phase, moments)?;
            if !(residual <= 1.0e-10 * energy.value().abs().max(1.0e-6)) {
                return Err(invalid(format!(
                    "the AES energy is not the bilinear form ½ V·M of its own potentials \
                     (|E − ½V·M| = {residual:.3e}), so the moment completion would be wrong"
                )));
            }
            sectors.push(SectorEnergy {
                name: "aes_mult",
                energy,
            });
        }
        if let Some(aniso) = self.aniso.as_ref().filter(|_| reads("aniso")) {
            let _sector = crate::profiler::profile_scope("frozen.sector.aniso");
            let anisotropy = matrix(blocks.and_then(|blocks| blocks.anisotropy.as_ref()), &|| {
                aniso_matrix_jet(&self.seed, aniso, factors, self.nao)
            })?;
            sectors.push(SectorEnergy {
                name: "h0_anisotropy",
                energy: jet_trace_jets(density, &anisotropy),
            });
        }
        // The atomic energy increments of an NN model that follows the
        // geometry: an offset no density or matrix element reads.
        if let Some(offset) = geometry.parameters.energy_offset.filter(|_| reads("increment")) {
            sectors.push(SectorEnergy {
                name: "increment",
                energy: offset,
            });
        }
        let mut total = Jet::<D, O, N>::constant(0.0);
        for sector in &sectors {
            total += sector.energy;
        }
        Ok(FrozenEnergy { sectors, total })
    }

    /// The Jet matrix builder seed of this context's geometry (build Route-A or table
    /// seeds of any direction set on it).
    pub(crate) fn seed(&self) -> &CartesianOverlapSeed {
        &self.seed
    }

    /// Disable the default cache only for comparisons with the Taylor reference.
    #[cfg(test)]
    pub(crate) fn disable_static_blocks(&mut self) {
        self.seed.disable_static_blocks();
    }

    /// `∂E/∂f` of the features the density head of the shifts reads, at the
    /// populations of a closed shell; empty without a head.
    pub(crate) fn density_feature_slopes(&self) -> Result<Vec<f64>> {
        let Some(head) = &self.potential.density_head else {
            return Ok(Vec::new());
        };
        let charges = path_hessian::mulliken_atom_charges(self)?;
        let slopes = head.reverse(&charges, &vec![0.0; self.nat], None, None)?;
        Ok([slopes.scalars, slopes.rows].concat())
    }

    /// Whether this context describes a molecule (no cell, home image only).
    pub(crate) fn is_molecular(&self) -> bool {
        self.cell.is_none()
    }

    /// The frozen functional on an arbitrary seed of THIS context's geometry
    /// — a Route-A seed of any order, a table seed, molecular or periodic
    /// (the generic frozen-energy engine). The reciprocal phase is the general one (correct for every
    /// direction mix; unused on a molecule).
    pub(crate) fn on_seed<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        self.frozen_energy(geometry, ReciprocalPhase::General)
    }

    /// `−F·μ(P; R)` alone, with the derivatives of [`Self::on_seed`] along
    /// the field legs of `geometry` and any other.
    pub(crate) fn field_sector_on_seed<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        let density = jet_constant_matrix::<D, O, N>(self.density);
        self.frozen_energy_selected(
            geometry,
            &density,
            None,
            ReciprocalPhase::General,
            Some("field"),
        )
    }

    /// [`Self::on_seed`] over a Jet-valued density (see
    /// [`Self::frozen_energy_with_density`]).
    pub(crate) fn on_seed_with_density<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        density: &JetMat<Jet<D, O, N>>,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        self.frozen_energy_with_density(geometry, density, ReciprocalPhase::General)
    }

    /// [`Self::on_seed_with_density`] with the reciprocal-phase convention
    /// chosen by the CALLER.
    ///
    /// [`ReciprocalPhase::General`] is the safe default and what
    /// [`Self::on_seed_with_density`] uses. A seed whose every GEOMETRY
    /// direction is a pure strain (the density variables move no nucleus, so
    /// `G·r` has no component along them either) may pass
    /// [`ReciprocalPhase::StrainInvariant`] instead: `G(F)·r(F) = G⁰·r⁰` for
    /// every affine `F`, so the phase is a constant and the Jet algebra of
    /// the reciprocal sum collapses to one `f64` dot product per `(G, pair)`.
    /// On the order-3 six-variable pass of the analytic TOEC route that is
    /// the difference between carrying an 84-coefficient Jet through the
    /// Ewald long range and not.
    ///
    /// Choosing it for a seed that carries any CARTESIAN direction would
    /// silently delete the surviving `u` components — the convention's own
    /// documentation and the periodic and strain Jet seeds gate pin both halves of that statement, and
    /// the caller is responsible for the precondition.
    pub(crate) fn on_seed_with_density_phase<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        density: &JetMat<Jet<D, O, N>>,
        phase: ReciprocalPhase,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        self.frozen_energy_with_density(geometry, density, phase)
    }

    /// The functional on an OPEN-SHELL reference over per-spin density Jets
    /// (the open-shell frozen-kernel engine): the total-density sectors read `α + β`, the exchange and
    /// spin sectors read the pair.
    ///
    /// # Errors
    /// A closed-shell context; a shape mismatch; the sector errors.
    pub(crate) fn on_seed_with_spin_densities<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        alpha: &JetMat<Jet<D, O, N>>,
        beta: &JetMat<Jet<D, O, N>>,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        self.on_seed_with_spin_densities_for_parameter(geometry, alpha, beta, None)
    }

    /// Partial frozen functional for a mixed parameter derivative only.
    pub(crate) fn on_seed_with_spin_densities_for_parameter<
        const D: usize,
        const O: usize,
        const N: usize,
    >(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        alpha: &JetMat<Jet<D, O, N>>,
        beta: &JetMat<Jet<D, O, N>>,
        parameter_class: Option<&str>,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        if self.spin.is_none() {
            return Err(invalid(
                "per-spin density directions on a closed-shell frozen functional".to_string(),
            ));
        }
        for (name, m) in [("alpha", alpha), ("beta", beta)] {
            if m.len() != self.nao || m.iter().any(|row| row.len() != self.nao) {
                return Err(invalid(format!(
                    "the frozen functional's {name} Jet density must be {nao}x{nao}",
                    nao = self.nao
                )));
            }
        }
        let total: JetMat<Jet<D, O, N>> = alpha
            .iter()
            .zip(beta.iter())
            .map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect())
            .collect();
        self.frozen_energy_selected(
            geometry,
            &total,
            Some((alpha, beta)),
            ReciprocalPhase::General,
            parameter_class,
        )
    }

    /// The AO-pair factors of this functional on a seed of its geometry.
    ///
    /// # Errors
    /// The seed errors.
    pub(crate) fn blocks<const D: usize, const O: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<D, O, N>>,
    ) -> Result<FrozenBlocks<Jet<D, O, N>>> {
        let _scope = crate::profiler::profile_scope("frozen.blocks");
        let seed = &self.seed;
        Ok(FrozenBlocks {
            overlap: jet_square_matrix(seed, geometry, MatrixKind::RawOverlap, self.nao)?,
            h0: Some(jet_square_matrix(seed, geometry, MatrixKind::H0, self.nao)?),
            projector: self
                .acp
                .as_ref()
                .map(|_| jet_projector_matrix(seed, geometry, self.nao))
                .transpose()?,
            anisotropy: self
                .aniso
                .as_ref()
                .map(|aniso| aniso_matrix_jet(seed, aniso, geometry, self.nao))
                .transpose()?,
            moments: self
                .aes
                .as_ref()
                .map(|aes| {
                    aes_pair_moments(seed, aes, geometry, &moment_shell_pairs(seed.shells().len()))
                })
                .transpose()?,
        })
    }

    /// The functional with its geometry-only factors on the seed `factors`,
    /// whose directions are the first `GD` of `geometry`, and its AO-pair
    /// factors `blocks` on the same directions ([`Self::frozen_energy_staged`]);
    /// `density` is the total density, and an open-shell context reads
    /// `spin_densities` as well.
    ///
    /// # Errors
    /// Seeds whose base geometries disagree, a shape mismatch, the sector
    /// errors.
    pub(crate) fn on_seeds<
        const GD: usize,
        const GO: usize,
        const GN: usize,
        const D: usize,
        const O: usize,
        const N: usize,
    >(
        &self,
        factors: &SeededGeometry<Jet<GD, GO, GN>>,
        blocks: &FrozenBlocks<Jet<GD, GO, GN>>,
        geometry: &SeededGeometry<Jet<D, O, N>>,
        density: &JetMat<Jet<D, O, N>>,
        spin_densities: Option<(&JetMat<Jet<D, O, N>>, &JetMat<Jet<D, O, N>>)>,
    ) -> Result<FrozenEnergy<Jet<D, O, N>>> {
        if self.spin.is_some() != spin_densities.is_some() {
            return Err(invalid(
                "the staged frozen functional takes per-spin densities exactly on an open-shell \
                 state"
                    .to_string(),
            ));
        }
        let same_base = factors.positions.len() == geometry.positions.len()
            && factors
                .positions
                .iter()
                .flatten()
                .zip(geometry.positions.iter().flatten())
                .all(|(x, y)| x.value() == y.value());
        if !same_base {
            return Err(invalid(
                "the staged frozen functional needs two seeds of one geometry".to_string(),
            ));
        }
        self.frozen_energy_staged(
            factors,
            Some(blocks),
            geometry,
            density,
            spin_densities,
            ReciprocalPhase::General,
            None,
        )
    }

    /// The converged per-spin densities as Jet matrices carrying
    /// `directions[k] = (variable, X_α, X_β)` on the Jet variable `variable`:
    /// `P^σ(s) = P^σ + Σ_k s_{variable[k]} X^σ_k` (the open-shell frozen-kernel engine).
    ///
    /// # Errors
    /// A closed-shell context; a variable outside the Jet; a shape mismatch.
    pub(crate) fn spin_density_jets<const D: usize, const O: usize, const N: usize>(
        &self,
        directions: &[(usize, &Matrix, &Matrix)],
    ) -> Result<(JetMat<Jet<D, O, N>>, JetMat<Jet<D, O, N>>)> {
        let spin = self.spin.as_ref().ok_or_else(|| {
            invalid("per-spin density directions on a closed-shell frozen functional".to_string())
        })?;
        let mut alpha = jet_constant_matrix::<D, O, N>(&spin.alpha);
        let mut beta = jet_constant_matrix::<D, O, N>(&spin.beta);
        for &(variable, x_alpha, x_beta) in directions {
            if variable >= D {
                return Err(invalid(format!(
                    "density direction on Jet variable {variable} of a {D}-variable Jet"
                )));
            }
            for (name, x, target) in [("alpha", x_alpha, &mut alpha), ("beta", x_beta, &mut beta)] {
                if x.nrows() != self.nao || x.ncols() != self.nao {
                    return Err(invalid(format!(
                        "a {name} density direction must be {nao}x{nao}, got {}x{}",
                        x.nrows(),
                        x.ncols(),
                        nao = self.nao
                    )));
                }
                for i in 0..self.nao {
                    for j in 0..self.nao {
                        target[i][j] += Jet::<D, O, N>::variable(0.0, variable) * x[(i, j)];
                    }
                }
            }
        }
        Ok((alpha, beta))
    }

    /// The converged density as a Jet matrix carrying `directions[k]` on the
    /// Jet variable `variable[k]`: `P(s) = P + Σ_k s_{variable[k]} X_k`.
    pub(crate) fn density_jet<const D: usize, const O: usize, const N: usize>(
        &self,
        directions: &[(usize, &Matrix)],
    ) -> Result<JetMat<Jet<D, O, N>>> {
        let mut density = jet_constant_matrix::<D, O, N>(self.density);
        for &(variable, x) in directions {
            if variable >= D {
                return Err(invalid(format!(
                    "density direction on Jet variable {variable} of a {D}-variable Jet"
                )));
            }
            if x.nrows() != self.nao || x.ncols() != self.nao {
                return Err(invalid(format!(
                    "a density direction must be {nao}x{nao}, got {}x{}",
                    x.nrows(),
                    x.ncols(),
                    nao = self.nao
                )));
            }
            let variable_jet = Jet::<D, O, N>::variable(0.0, variable);
            for i in 0..self.nao {
                for j in 0..self.nao {
                    density[i][j] += variable_jet * x[(i, j)];
                }
            }
        }
        Ok(density)
    }

    /// The frozen functional on the six Voigt strain directions of `basis`
    /// (one `Jet<6, 2, 28>`).
    pub(crate) fn pure_strain(&self, basis: StrainBasis) -> Result<FrozenEnergy<StrainJet>> {
        let mut tensors = [[[0.0f64; 3]; 3]; 6];
        for (voigt, tensor) in tensors.iter_mut().enumerate() {
            *tensor = crate::elastic::voigt_strain_in(basis, voigt, 1.0)?;
        }
        self.pure_strain_in(&tensors)
    }

    /// The frozen functional on six ARBITRARY (not necessarily symmetric)
    /// strain directions: the deformation family `F(b) = 1 + Σ_I b_I ε^{(I)}`
    /// applied to THIS context's geometry, as one `Jet<6, 2, 28>`.
    ///
    /// [`Self::pure_strain`] is the special case `ε^{(I)} = E^{(I)}`, the
    /// Voigt basis tensors. The general form is what a re-seeded PROBE of the
    /// second-derivative gate needs. A probe built at `F₁ = 1 + a E^{(J)}`
    /// reports `∂/∂b Ψ((1 + b ε)F₁)` — a derivative in the COMPOSED
    /// parametrisation — so seeding it with `ε = E^{(I)} F₁⁻¹` makes
    /// `dF/db|₀ = E^{(I)} F₁⁻¹ F₁ = E^{(I)}` and the reported gradient exactly
    /// the SINGLE-FRAME `∂Ψ/∂F : E^{(I)}` at the strained point. That is the
    /// object whose `a`-derivative is the Jet's own Hessian, with no
    /// composition correction and no symmetrisation of `∂Ψ/∂F` anywhere.
    ///
    /// The reciprocal phase stays [`ReciprocalPhase::StrainInvariant`]: the
    /// identity `G(F)·r(F) = G⁰·r⁰` holds for EVERY affine `F`, symmetric or
    /// not (`G` transforms with `F^{-T}` and `r` with `F`), so the constant
    /// phase is exact here too.
    pub(crate) fn pure_strain_in(
        &self,
        tensors: &[[[f64; 3]; 3]; 6],
    ) -> Result<FrozenEnergy<StrainJet>> {
        let dirs = tensors.iter().map(|t| Direction::Strain(*t)).collect();
        let directions = JetDirections::new(dirs, 2)?;
        let geometry = self.seed.seed::<6, 2, 28>(&directions)?;
        self.frozen_energy(&geometry, ReciprocalPhase::StrainInvariant)
    }

    /// The frozen functional on one Cartesian dof (`3κ + β`) and one Voigt
    /// direction of `basis` (one `Jet<2, 2, 6>`, the post-strain Cartesian
    /// frame): one entry of [`Self::mixed_block`] at a time, for the gates.
    #[cfg(test)]
    pub(crate) fn mixed(
        &self,
        basis: StrainBasis,
        dof: usize,
        voigt: usize,
    ) -> Result<FrozenEnergy<MixedJet>> {
        let mut pattern = vec![[0.0; 3]; self.nat];
        pattern[dof / 3][dof % 3] = 1.0;
        let directions = JetDirections::new(
            vec![
                Direction::Cartesian(pattern),
                voigt_strain_direction(basis, voigt, 1.0)?,
            ],
            2,
        )?;
        let geometry = self.seed.seed::<2, 2, 6>(&directions)?;
        self.frozen_energy(&geometry, ReciprocalPhase::General)
    }

    /// The whole mixed block `∂²E_frozen/∂u_{κβ}∂v_I`, `[3κ+β][I]`, of the
    /// functional `evaluate` runs on a seed: `9 N` evaluations of one
    /// coordinate and two strains each. Larger groups need fewer evaluations
    /// but a Jet product grows faster than the entries it holds: on a
    /// three-atom cell one, two and three strains per evaluation took 23.9,
    /// 19.5 and 21.2 s for the whole relaxed-ion tensor, and three coordinates
    /// with three strains took 31.4 s.
    pub(crate) fn mixed_block(
        &self,
        basis: StrainBasis,
        evaluate: impl Fn(&SeededGeometry<Jet<3, 2, 10>>) -> Result<FrozenEnergy<Jet<3, 2, 10>>> + Sync,
    ) -> Result<Vec<[f64; 6]>> {
        use rayon::prelude::*;
        let passes = (0..9 * self.nat)
            .into_par_iter()
            .map(|pass| {
                let (dof, first) = (pass / 3, 2 * (pass % 3));
                let mut pattern = vec![[0.0; 3]; self.nat];
                pattern[dof / 3][dof % 3] = 1.0;
                let list = vec![
                    Direction::Cartesian(pattern),
                    voigt_strain_direction(basis, first, 1.0)?,
                    voigt_strain_direction(basis, first + 1, 1.0)?,
                ];
                let geometry = self.seed.seed::<3, 2, 10>(&JetDirections::new(list, 2)?)?;
                Ok(evaluate(&geometry)?.total.hessian()[0])
            })
            .collect::<Result<Vec<_>>>()?;
        let mut mixed = vec![[0.0; 6]; 3 * self.nat];
        for (pass, row) in passes.iter().enumerate() {
            let first = 2 * (pass % 3);
            mixed[pass / 3][first..first + 2].copy_from_slice(&row[1..]);
        }
        Ok(mixed)
    }
}

// ---------------------------------------------------------------------------
// The frozen second derivatives as f64 tables
// ---------------------------------------------------------------------------

/// `E^{(εε)}_frozen` (and, when requested, `E^{(Rε)}_frozen`) on one
/// converged state, in one [`StrainBasis`] (`CONV-VOIGT`).
#[derive(Clone, Debug)]
pub struct FrozenStrainSecondDerivative {
    /// The Voigt amplitude convention of every table below.
    pub basis: StrainBasis,
    /// `∂²E_frozen/∂v_I∂v_J` (Eh), symmetric by construction (both slots are
    /// the same Jet coefficient).
    pub pure: [[f64; 6]; 6],
    /// `∂²E_frozen/∂u_{κβ}∂v_I` (Eh/bohr), `[3κ+β][I]`, in the
    /// [`MixedDerivativeFrame::PostStrainCartesian`] frame of the seed;
    /// empty when the mixed block was not requested.
    pub mixed: Vec<[f64; 6]>,
    /// `∂E_frozen/∂v_I` (Eh) — at the SCF solution the analytic
    /// `V·σ_I`, which is how the assembly is gated against the production
    /// stress.
    pub first: [f64; 6],
    /// `E_frozen` at the base point (Eh): the sum of the sector energies.
    pub value: f64,
    /// The ledger names of the sectors assembled, in assembly order.
    pub sectors: Vec<&'static str>,
    /// Per-sector `(name, value, ∂/∂v, ∂²/∂v∂v)` of the pure block, for the
    /// per-sector gates.
    pub sector_pure: Vec<(&'static str, f64, [f64; 6], [[f64; 6]; 6])>,
    /// Always [`Provenance::Analytic`]: every entry is a Jet coefficient of
    /// the frozen functional.
    pub provenance: Provenance,
}

impl FrozenStrainSecondDerivative {
    /// `max |∂²E_frozen/∂v∂v|` — the non-vacuity measure a gate must clear.
    pub fn max_abs_pure(&self) -> f64 {
        self.pure
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()))
    }

    /// `max |∂²E_frozen/∂u∂v|` over the mixed block.
    pub fn max_abs_mixed(&self) -> f64 {
        self.mixed
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()))
    }
}

/// The frozen second strain derivatives of a converged closed-shell periodic
/// state (derivative buffers not required — the functional reads `P`, `W` and
/// the converged kernels only).
///
/// `with_mixed` adds the `3N × 6` mixed block (9N further Jet
/// evaluations of the whole functional).
///
/// # Errors
/// Everything `FrozenContext::gather` (crate-private) refuses; a seed whose descriptor
/// legs are not exact to order 2.
pub(crate) fn frozen_strain_second_derivative_for_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    basis: StrainBasis,
    with_mixed: bool,
) -> Result<FrozenStrainSecondDerivative> {
    let ctx = FrozenContext::gather(calculator, molecule, options, generated, density)?;
    let pure = ctx.pure_strain(basis)?;
    let sector_pure: Vec<(&'static str, f64, [f64; 6], [[f64; 6]; 6])> = pure
        .sectors
        .iter()
        .map(|sector| {
            (
                sector.name,
                sector.energy.value(),
                sector.energy.gradient(),
                sector.energy.hessian(),
            )
        })
        .collect();
    let mut mixed = Vec::new();
    if with_mixed {
        mixed = ctx.mixed_block(basis, |geometry| {
            ctx.frozen_energy(geometry, ReciprocalPhase::General)
        })?;
    }
    Ok(FrozenStrainSecondDerivative {
        basis,
        pure: pure.total.hessian(),
        mixed,
        first: pure.total.gradient(),
        value: pure.total.value(),
        sectors: pure.sectors.iter().map(|sector| sector.name).collect(),
        sector_pure,
        provenance: Provenance::Analytic,
    })
}

// ---------------------------------------------------------------------------
// The 2n+1 assemblies: C (clamped ion), Λ, C^rel
// ---------------------------------------------------------------------------

/// The analytic clamped-ion elastic tensor with the pieces it was built from.
#[derive(Clone, Debug)]
pub struct AnalyticClampedIonElastic {
    /// The engineering-Voigt tensor (Eh/bohr³), deliberately NOT
    /// symmetrized: the response term `Tr[F^{(I)}P^{(J)}] − Tr[S^{(I)}W^{(J)}]`
    /// is symmetric only through the interchange identity, so
    /// `C_IJ = C_JI` stays a measurable gate.
    pub constants: ElasticConstants,
    /// The frozen block `E^{(εε)}_frozen` in the engineering basis (Eh).
    pub frozen: [[f64; 6]; 6],
    /// The response block `Tr[F^{(I)}P^{(J)}] − Tr[S^{(I)}W^{(J)}]` in the
    /// engineering basis (Eh).
    pub response: [[f64; 6]; 6],
    /// `max |C_IJ − C_JI|` (Eh/bohr³) — the interchange residual of the six
    /// strain solves (design §15(c)).
    pub asymmetry: f64,
    /// Every strain CPHF solve converged (the SCF is refused if not).
    pub converged: bool,
    /// The solver's `WARNING [cpscf]` lines.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] when every solve converged, else
    /// [`Provenance::Unconverged`].
    pub provenance: Provenance,
}

/// Everything the `2n+1` strain assemblies share: one converged state, the
/// frozen tables and the six strain solves.
struct Assembled {
    volume: f64,
    frozen: FrozenStrainSecondDerivative,
    response: StrainDensityResponse,
    /// `Tr[F^{(I)}P^{(J)}] − Tr[S^{(I)}W^{(J)}]` in the assembly basis.
    response_block: [[f64; 6]; 6],
    /// The Cartesian forces `F_κ = −∂E/∂R_κ` of the reference (Eh/bohr).
    forces: Vec<[f64; 3]>,
    /// `Λ` in the assembly basis, POST-strain frame (mixed frozen block +
    /// response), when the mixed block was requested.
    lambda_post: Vec<[f64; 6]>,
}

fn require_cell<'a>(molecule: &'a Molecule, what: &str) -> Result<&'a Lattice> {
    molecule.cell().ok_or_else(|| {
        invalid(format!(
            "{what} requires a periodic input (a cell): it is a strain derivative of the \
             crystal energy, and a molecule has no cell to strain"
        ))
    })
}

fn assemble(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    basis: StrainBasis,
    solver: &ResponseSolverConfig,
    with_mixed: bool,
) -> Result<Assembled> {
    let cell = require_cell(molecule, "the analytic strain second derivative")?;
    let volume = cell.volume();
    for voigt in 0..6 {
        basis.shear_weight(voigt)?;
    }
    let mut scf_options = crate::nn::path::fitted(options, molecule)?;
    scf_options.include_derivative_buffers = true;
    let (point, mut generated) =
        calculator.calculate_with_generated_state(molecule, scf_options.clone())?;
    let forces: Vec<[f64; 3]> = point
        .gradient
        .iter()
        .map(|g| [-g[0], -g[1], -g[2]])
        .collect();
    let density = generated.electronic_state.density.clone().ok_or_else(|| {
        invalid("the analytic strain assembly needs the converged density".to_string())
    })?;
    let frozen = frozen_strain_second_derivative_for_state(
        calculator,
        molecule,
        &scf_options,
        &generated,
        &density,
        basis,
        with_mixed,
    )?;
    // `F^{(R)}` BEFORE the solves borrow the potential mutably.
    let fock_r: Vec<Matrix> = if with_mixed {
        crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            calculator,
            molecule,
            &scf_options,
            &generated,
            &density,
        )?
    } else {
        Vec::new()
    };
    let overlap_r: Vec<Matrix> = if with_mixed {
        generated
            .electronic_state
            .overlap_derivatives
            .clone()
            .ok_or_else(|| {
                invalid("the analytic Λ needs the overlap derivative buffers".to_string())
            })?
    } else {
        Vec::new()
    };
    let response = strain_density_response_for_state(
        calculator,
        molecule,
        &scf_options,
        &mut generated,
        basis,
        solver,
    )?;
    let mut response_block = [[0.0; 6]; 6];
    for i in 0..6 {
        let f_i = response.fock.voigt(basis, i)?;
        let s_i = response.overlap.voigt(basis, i)?;
        for j in 0..6 {
            response_block[i][j] = f_i.trace_product(&response.density[j])?
                - s_i.trace_product(&response.energy_weighted[j])?;
        }
    }
    let mut lambda_post = Vec::new();
    if with_mixed {
        let ndof = 3 * molecule.len();
        lambda_post = vec![[0.0; 6]; ndof];
        for c in 0..ndof {
            for i in 0..6 {
                lambda_post[c][i] = frozen.mixed[c][i]
                    + fock_r[c].trace_product(&response.density[i])?
                    - overlap_r[c].trace_product(&response.energy_weighted[i])?;
            }
        }
    }
    Ok(Assembled {
        volume,
        frozen,
        response,
        response_block,
        forces,
        lambda_post,
    })
}

impl Assembled {
    /// The clamped-ion tensor in the ENGINEERING basis (Eh/bohr³), with its
    /// two blocks and the interchange residual.
    fn clamped(&self, basis: StrainBasis) -> Result<AnalyticClampedIonElastic> {
        let mut frozen = [[0.0; 6]; 6];
        let mut response = [[0.0; 6]; 6];
        let mut voigt = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                frozen[i][j] =
                    basis.second_derivative_to_engineering(i, j, self.frozen.pure[i][j])?;
                response[i][j] =
                    basis.second_derivative_to_engineering(i, j, self.response_block[i][j])?;
                voigt[i][j] = (frozen[i][j] + response[i][j]) / self.volume;
            }
        }
        let mut asymmetry = 0.0_f64;
        for i in 0..6 {
            for j in 0..6 {
                asymmetry = asymmetry.max((voigt[i][j] - voigt[j][i]).abs());
            }
        }
        // The base stress: the frozen first derivative IS `V σ_I` at the SCF
        // solution (engineering Voigt through the registry).
        let mut base_stress = [[0.0; 3]; 3];
        for (voigt_index, &(a, b)) in VOIGT_PAIRS.iter().enumerate() {
            let sigma = basis
                .first_derivative_to_engineering(voigt_index, self.frozen.first[voigt_index])?
                / self.volume;
            base_stress[a][b] = sigma;
            base_stress[b][a] = sigma;
        }
        let bulk_modulus = (voigt[0][0]
            + voigt[1][1]
            + voigt[2][2]
            + 2.0 * (voigt[0][1] + voigt[0][2] + voigt[1][2]))
            / 9.0;
        Ok(AnalyticClampedIonElastic {
            constants: ElasticConstants {
                voigt,
                bulk_modulus,
                base_stress,
                relaxed_ions: false,
                strain_step: 0.0,
            },
            frozen,
            response,
            asymmetry,
            converged: self.response.converged(),
            warnings: self.response.warnings().to_vec(),
            provenance: self.response.provenance,
        })
    }

    /// `Λ` as an [`InternalStrain`] in `basis` and `frame`.
    fn internal_strain(
        &self,
        basis: StrainBasis,
        frame: MixedDerivativeFrame,
    ) -> Result<InternalStrain> {
        post_strain_internal_strain(
            self.lambda_post.clone(),
            &self.forces,
            basis,
            frame,
            self.response.converged(),
            self.response.warnings().to_vec(),
            self.response.provenance,
        )
    }
}

/// An analytic `Λ` assembled in the post-strain Cartesian frame, with its
/// reference forces' frame-correction table, converted to `frame`. Shared by
/// the restricted assembly and the open-shell one
/// (`strain_response_uhf::relaxed_ion_elastic_blocks_unrestricted`).
pub(crate) fn post_strain_internal_strain(
    lambda_post: Vec<[f64; 6]>,
    forces: &[[f64; 3]],
    basis: StrainBasis,
    frame: MixedDerivativeFrame,
    converged: bool,
    warnings: Vec<String>,
    provenance: Provenance,
) -> Result<InternalStrain> {
    let mut frame_correction = vec![[0.0; 6]; 3 * forces.len()];
    for (atom, force) in forces.iter().enumerate() {
        for beta in 0..3 {
            for voigt in 0..6 {
                frame_correction[3 * atom + beta][voigt] =
                    MixedDerivativeFrame::affine_force_correction(basis, voigt, beta, *force)?;
            }
        }
    }
    let post = InternalStrain {
        lambda: lambda_post,
        route: InternalStrainRoute::Analytic,
        frame: MixedDerivativeFrame::PostStrainCartesian,
        basis,
        base_forces: forces.to_vec(),
        frame_correction,
        converged,
        warnings,
        provenance,
    };
    post.in_frame(frame)
}

/// The closed-shell `Λ` in the post-strain Cartesian frame (the raw
/// `lambda_post`), for the open-shell twin gate.
#[cfg(test)]
pub(crate) fn analytic_lambda_post(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    solver: &ResponseSolverConfig,
) -> Result<Vec<[f64; 6]>> {
    Ok(assemble(calculator, molecule, options, StrainBasis::Engineering, solver, true)?.lambda_post)
}

/// The analytic clamped-ion elastic tensor of design §7:
/// `V·C_IJ = E^{(IJ)}_frozen + Tr[F^{(I)}P^{(J)}] − Tr[S^{(I)}W^{(J)}]`
/// over the six strain CPHF solves, assembled in `basis` and reported in the
/// engineering Voigt convention of [`crate::elastic::elastic_constants`].
///
/// One SCF (derivative buffers on), one `Jet<6, 2, 28>` pass over the frozen
/// functional, six strain solves.
///
/// # Errors
/// Everything `FrozenContext::gather` (crate-private) and the strain solves
/// refuse.
///
/// # VALIDATED, and the reference was the party that moved
///
/// The acceptance gate
/// `analytic_clamped_ion_elastic_constants_meet_the_stress_finite_difference`
/// stood at `max |C_analytic − C_FD| = 8.729e-4` Eh/bohr³ against the design §7
/// bound of `1e-5`, and **all of it was the reference's FRAME**:
/// [`crate::elastic::elastic_constants`] differences the RAW stress, and
/// `periodic_stress` returns `σ = W/V(ε)` with `W` the virial about the
/// STRAINED configuration, so at a cell that carries stress that difference is
/// not `∂²E/∂ε²`. With the per-probe `G(ε) = V(ε)·σ(ε)·(1+ε)⁻¹` transform
/// `elastic::third_order` already uses, the miss falls to `9.456e-8`
/// (distorted NaCl) and `1.510e-7` (ideal NaCl) — a hundredfold inside the
/// bound, with NO tolerance loosened. The analytic side never moved; its
/// interchange asymmetry is `9.439e-15`. `docs/development.md` (§strain response) carries
/// the two hypotheses that were ruled out by measurement on the way.
///
/// Wired since the strain response wiring wave: [`crate::elastic::analytic_elastic_constants`]
/// is the production `--elastic` route for closed-shell cells, with the
/// finite-difference route kept as the cross gate (design §15(a)) and reachable
/// explicitly through `--elastic-fd`.
pub fn analytic_clamped_ion_elastic_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    basis: StrainBasis,
    solver: &ResponseSolverConfig,
) -> Result<AnalyticClampedIonElastic> {
    assemble(calculator, molecule, options, basis, solver, false)?.clamped(basis)
}

/// The analytic internal-strain tensor `Λ_{κβ,I} = ∂²E/∂v_I∂R_κβ` of design §7
/// with `R` as the Hellmann–Feynman index (six `U^ε` solves, no `U^R`):
/// `Λ = E^{(Rε)}_frozen + Tr[F^{(R)}P^{(ε)}] − Tr[S^{(R)}W^{(ε)}]`, then the
/// [`MixedDerivativeFrame`] rule with the reference forces to the frame the
/// options name (theory §9).
///
/// `F^{(R)}` is the production `hessian::fock_geometry` column; under PBC
/// its `aes_mult` / `charge.aes` rows are analytic since the periodic AES F_R ledger item closed
///, as in the periodic Hessian.
///
/// # Errors
/// Everything `FrozenContext::gather` (crate-private) and the strain solves
/// refuse; a missing overlap derivative buffer.
pub fn analytic_internal_strain_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_options: &InternalStrainOptions,
    solver: &ResponseSolverConfig,
) -> Result<InternalStrain> {
    if matches!(
        options.reference_class_for(molecule),
        crate::integrals::ReferenceClass::Unrestricted { .. }
    ) {
        return super::strain_response_uhf::internal_strain_unrestricted(
            calculator,
            molecule,
            options,
            strain_options,
            solver,
        );
    }
    assemble(
        calculator,
        molecule,
        options,
        strain_options.basis,
        solver,
        true,
    )?
    .internal_strain(strain_options.basis, strain_options.frame)
}

/// Both `C` and `Λ` from ONE state and ONE set of strain solves.
pub fn analytic_clamped_and_internal(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_options: &InternalStrainOptions,
    solver: &ResponseSolverConfig,
) -> Result<(AnalyticClampedIonElastic, InternalStrain)> {
    let assembled = assemble(
        calculator,
        molecule,
        options,
        strain_options.basis,
        solver,
        true,
    )?;
    Ok((
        assembled.clamped(strain_options.basis)?,
        assembled.internal_strain(strain_options.basis, strain_options.frame)?,
    ))
}

/// The analytic relaxed-ion elastic tensor `C^rel = C − (1/V) ΛᵀΦ⁺Λ` with the
/// analytic `C` and `Λ` above and the Γ analytic Hessian `Φ` with its three
/// rigid translations projected out (`elastic::internal_strain`'s
/// pseudo-inverse) — the analytic sibling of
/// [`crate::elastic::internal_strain::relaxed_ion_elastic_constants`], which
/// stays the finite-difference cross gate.
///
/// `Λ` is taken in the [`MixedDerivativeFrame::PreStrainAffine`] frame; at
/// the internal equilibrium the identity requires, the frame term vanishes
/// and the choice is immaterial (theory §9).
///
/// # Errors
/// A reference geometry that is not at internal equilibrium (largest force
/// above `1e-4` Eh/bohr); everything the assemblies and the Hessian refuse.
pub fn analytic_relaxed_ion_elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_options: &InternalStrainOptions,
    solver: &ResponseSolverConfig,
) -> Result<RelaxedIonElastic> {
    let (_clamped, relaxed) =
        analytic_relaxed_ion_elastic_report(calculator, molecule, options, strain_options, solver)?;
    Ok(relaxed)
}

/// [`analytic_relaxed_ion_elastic_constants`] with the CLAMPED-ion report it
/// was built from beside it, so a caller that wants the `2n+1` blocks
/// (`E^{(εε)}_frozen`, the response term, the interchange residual) does not
/// pay for a second state, a second frozen pass and a second set of six strain
/// solves to get them.
///
/// # Errors
/// Exactly what [`analytic_relaxed_ion_elastic_constants`] refuses.
pub fn analytic_relaxed_ion_elastic_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_options: &InternalStrainOptions,
    solver: &ResponseSolverConfig,
) -> Result<(AnalyticClampedIonElastic, RelaxedIonElastic)> {
    let cell = require_cell(molecule, "the analytic relaxed-ion elastic constants")?;
    let volume = cell.volume();
    let basis = strain_options.basis;
    let assembled = assemble(calculator, molecule, options, basis, solver, true)?;
    let clamped = assembled.clamped(basis)?;
    let internal = assembled.internal_strain(basis, MixedDerivativeFrame::PreStrainAffine)?;
    let residual_force = internal
        .base_forces
        .iter()
        .flatten()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    if residual_force > 1.0e-4 {
        return Err(invalid(format!(
            "relaxed-ion elastic constants need a geometry at INTERNAL equilibrium (C^rel = C − \
             ΛᵀΦ⁺Λ is an equilibrium identity, theory §9); the largest residual force is \
             {residual_force:.3e} Eh/bohr — relax the positions at fixed cell first"
        )));
    }
    let hessian = crate::hessian::analytic_hessian_report(calculator, molecule, options)?;
    let crate::elastic::internal_strain::StrainRelaxation {
        correction, acoustic_residual, modes_kept,
    } = crate::elastic::internal_strain::strain_relaxation(
        &hessian.cartesian, molecule.len(), &internal.lambda, volume, basis,
    )?;
    let mut relaxed = clamped.constants.voigt;
    for (i, row) in relaxed.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value -= correction[i][j];
        }
    }
    let converged = hessian.converged && clamped.converged;
    let mut warnings = hessian.warnings.clone();
    warnings.extend(clamped.warnings.iter().cloned());
    let (residual, iterations) = match (hessian.provenance, clamped.provenance) {
        (
            Provenance::Unconverged {
                residual,
                iterations,
            },
            _,
        )
        | (
            _,
            Provenance::Unconverged {
                residual,
                iterations,
            },
        ) => (residual, iterations),
        _ => (hessian.max_cg_residual, 0),
    };
    let provenance = Provenance::from_convergence(converged, residual, iterations);
    let relaxed_report = RelaxedIonElastic {
        clamped: clamped.constants.voigt,
        relaxed,
        internal_strain_correction: correction,
        internal_strain: internal,
        acoustic_residual,
        modes_kept,
        converged,
        warnings,
        provenance,
    };
    Ok((clamped, relaxed_report))
}

/// The frozen functional evaluated on a PROBE geometry (a strained or
/// displaced copy of the reference cell) with the REFERENCE state's `P`, `W`
/// and converged kernel constants, seeded with the SIX VOIGT directions of
/// `basis` — i.e. the probe's own frame. Everything geometric (positions,
/// lattice, image sets, descriptors, basis coefficients) is rebuilt on the
/// probe; nothing electronic moves.
///
/// This is the reference of the MIXED gate, where the probe is displaced and
/// not strained, so the probe's strain seed and the reference cell's agree up
/// to the documented `CONV-FRAME` pre/post-strain force term. For a STRAINED
/// probe the six Voigt directions are strains applied from the deformed cell,
/// which is a different parametrisation from the reference frame's — the pure
/// gate reparametrises with `FrozenContext::pure_strain_in` instead and uses
/// this entry only to measure what that reparametrisation is worth.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn frozen_energy_on_probe(
    calculator: &GxtbCalculator,
    probe: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    basis: StrainBasis,
) -> Result<FrozenEnergy<StrainJet>> {
    FrozenContext::gather(calculator, probe, options, generated, density)?.pure_strain(basis)
}

/// The ledger's coverage claim, cross-checked against the sectors this
/// module actually assembles for `options`: every active ledger sector must
/// be covered, and every covered-and-active name must be one the assembly
/// produces.
pub fn ledger_is_complete(options: &GeneratedScfOptions) -> bool {
    frozen_strain_second_ledger(options)
        .iter()
        .all(|sector| !sector.active || sector.covered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::ElectronicState;
    use crate::elastic::{strained_molecule, stress_to_voigt, voigt_strain_in};
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    const ANGSTROM: f64 = 1.889_726_124_626_2;

    /// The three rotation generators seeded as (non-symmetric) strain
    /// directions, padded to the six a `StrainJet` carries.
    ///
    /// A Jet seeded with `L^{(d)}` reports
    /// `g_d = Σ_ab Ψ'_ab L^{(d)}_ab = Ψ'_ab − Ψ'_ba`, i.e. TWICE the
    /// antisymmetric part of `∂Ψ/∂F` in that plane — the three components the
    /// six symmetric Voigt directions cannot see. The frozen functional is not
    /// rotation invariant (the AO density matrix is held fixed in the AO
    /// basis while the geometry turns), so these are not zero: MEASURED on the
    /// distorted-NaCl gate, `2asym(Ψ')` is `(+1.117e-4, +3.585e-4, −4.448e-4)`
    /// for `h0`, `(−2.185e-4, −7.294e-4, +8.831e-4)` for `overlap.pulay` and
    /// EXACTLY zero for `dispersion.atm`, which depends on distances alone.
    fn rotation_generator_directions() -> [[[f64; 3]; 3]; 6] {
        let mut dirs = [[[0.0f64; 3]; 3]; 6];
        dirs[0] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        dirs[1] = [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        dirs[2] = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
        dirs
    }

    /// `Σ_ab Ψ'_ab (E^{(I)}E^{(J)})_ab` — the term a probe seeded with the
    /// NAIVE Voigt directions puts into the reference, and the reason Gate 3
    /// does not seed them.
    ///
    /// # Where it comes from
    ///
    /// A probe re-seeded at `F₁ = 1 + a E^{(J)}` realises the COMPOSED
    /// deformation `F(a, b) = (1 + b ε)F₁`, so the gradient it reports along a
    /// direction `ε` is `Σ_ab Ψ'_ab (ε F₁)_ab`. With the naive `ε = E^{(I)}`
    /// that is
    ///
    /// ```text
    ///     g_I(a) = Σ_ab Ψ'_ab E^{(I)}_ab  +  a Σ_ab Ψ'_ab (E^{(I)}E^{(J)})_ab
    /// ```
    ///
    /// and the central difference of the second term is its own value — a
    /// FIRST-derivative-sized offset on a second derivative, not a truncation.
    ///
    /// # Why it cannot be subtracted off from the Voigt gradient
    ///
    /// The six Voigt components determine only the SYMMETRIC part of `Ψ'`
    /// (`E^{(K)}` is symmetric, so `g_K = Σ_ab sym(Ψ')_ab E^{(K)}_ab`), while
    /// `E^{(I)}E^{(J)}` carries an antisymmetric part whenever the two tensors
    /// do not commute. Reconstructing `Ψ'` from the Voigt gradient alone
    /// therefore leaves `Σ_ab asym(Ψ')_ab (E^{(I)}E^{(J)})_ab` behind — an
    /// `h`-INDEPENDENT offset that no Richardson extrapolation removes.
    /// MEASURED with `voigt_j = 0` on the distorted-NaCl gate, differencing
    /// naive probes and subtracting the symmetric reconstruction: `h0 [4][0]`
    /// left `−9.303e-5 / −9.207e-5 / −8.963e-5` at `h = 1e-3 / 5e-4 / 2.5e-4`
    /// against an antisymmetric leak of `−8.964e-5`, and `overlap.pulay [4][0]`
    /// left `+1.838e-4 / +1.833e-4 / +1.824e-4` against a leak of `+1.824e-4`.
    /// The leak IS the residual, to every digit the finite difference has.
    ///
    /// This function therefore takes BOTH halves of `∂Ψ/∂F`: `symmetric` is
    /// the six-component Voigt gradient and `antisymmetric` the three
    /// [`rotation_generator_directions`] gradients (`2 asym(Ψ')`), which
    /// together are the whole nine-component tensor. It is used only to PREDICT
    /// what the naive seed would cost, as the non-vacuity leg of Gate 3; the
    /// gate's own reference is reparametrised instead
    /// ([`reference_frame_directions`]), so nothing is corrected after the
    /// fact.
    fn frame_composition_term(
        basis: StrainBasis,
        symmetric: &[f64; 6],
        antisymmetric: &[f64; 3],
        voigt_i: usize,
        voigt_j: usize,
    ) -> f64 {
        // sym(Ψ') from the Voigt gradient: `g_K = Σ_ab Ψ'_ab E^{(K)}_ab`, so a
        // normal component reads straight off and a shear carries the factor
        // `2 w_K` of its two equal off-diagonal entries.
        let mut phi = [[0.0f64; 3]; 3];
        for (index, &(a, b)) in VOIGT_PAIRS.iter().enumerate() {
            if a == b {
                phi[a][a] = symmetric[index];
            } else {
                let weight = basis.shear_weight(index).expect("voigt index in range");
                let half = symmetric[index] / (2.0 * weight);
                phi[a][b] = half;
                phi[b][a] = half;
            }
        }
        // asym(Ψ') from the generators: `g_d = 2 asym(Ψ')_ab` in that plane.
        for (d, &(a, b)) in [(0usize, 1usize), (0, 2), (1, 2)].iter().enumerate() {
            let half = 0.5 * antisymmetric[d];
            phi[a][b] += half;
            phi[b][a] -= half;
        }
        let left = voigt_strain_in(basis, voigt_i, 1.0).expect("basis tensor");
        let right = voigt_strain_in(basis, voigt_j, 1.0).expect("basis tensor");
        let product = matmul3(&left, &right);
        let mut term = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                term += phi[a][b] * product[a][b];
            }
        }
        term
    }

    /// The six probe seed directions that put a re-seeded probe back in the
    /// REFERENCE frame: `ε^{(I)} = E^{(I)} (1 + a E^{(J)})⁻¹`.
    ///
    /// A probe built at `F₁ = 1 + a E^{(J)}` differentiates
    /// `Ψ((1 + b ε)F₁)`, whose `b`-tangent is `ε F₁`. Choosing
    /// `ε = E^{(I)}F₁⁻¹` makes that tangent `E^{(I)}` EXACTLY, at every
    /// amplitude and for every pair `(I, J)` — so the probe reports the
    /// single-frame `Σ_ab Ψ'_ab E^{(I)}_ab` and its central difference over
    /// `a` is `∂²Ψ/∂v_I∂v_J` with no correction, no symmetrisation of `Ψ'`
    /// and no leftover `h`-independent offset. This is a REPARAMETRISATION of
    /// the probe, not a correction of its answer.
    fn reference_frame_directions(
        basis: StrainBasis,
        voigt_j: usize,
        amplitude: f64,
    ) -> [[[f64; 3]; 3]; 6] {
        let mut f1 = voigt_strain_in(basis, voigt_j, amplitude).expect("basis tensor");
        for (i, row) in f1.iter_mut().enumerate() {
            row[i] += 1.0;
        }
        let inverse = inverse3(&f1);
        let mut tensors = [[[0.0f64; 3]; 3]; 6];
        for (voigt, tensor) in tensors.iter_mut().enumerate() {
            let ei = voigt_strain_in(basis, voigt, 1.0).expect("basis tensor");
            *tensor = matmul3(&ei, &inverse);
        }
        tensors
    }

    /// `m⁻¹` by the adjugate (3x3, used on `1 + a E^{(J)}` with `|a| ≤ 2e-3`,
    /// where the determinant is within `4e-3` of 1).
    fn inverse3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        assert!(d.abs() > 1.0e-6, "singular deformation (det = {d:.3e})");
        let mut out = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let (r0, r1) = ((j + 1) % 3, (j + 2) % 3);
                let (c0, c1) = ((i + 1) % 3, (i + 2) % 3);
                out[i][j] = (m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]) / d;
            }
        }
        out
    }

    fn matmul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    out[i][j] += a[i][k] * b[k][j];
                }
            }
        }
        out
    }

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// The tight SCF triple of `tests/internal_strain.rs`: the first-derivative
    /// gate compares two objects built from two separate SCFs.
    fn scf() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options.include_derivative_buffers = true;
        options
    }

    /// The distorted NaCl of the Maxwell gate: no symmetry, large forces.
    fn distorted_nacl() -> Molecule {
        let h = 5.6 * ANGSTROM / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.42, h - 0.31, h + 0.19],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            Lattice::new([[0.11, h, h + 0.07], [h, 0.05, h], [h + 0.09, h, -0.06]])
                .expect("sheared fcc"),
        )
    }

    fn converged(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> (GeneratedScfState, Matrix) {
        let generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        (generated, density)
    }

    fn term(breakdown: &crate::integrals::GeneratedSccFockBreakdown, name: &str) -> Option<f64> {
        breakdown
            .energy_terms
            .iter()
            .find(|term| term.name == name)
            .map(|term| term.energy)
    }

    /// Distorted water (bohr): no symmetry, so every Cartesian derivative
    /// component is non-trivial.
    fn distorted_water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.214, 1.711, 1.152],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.203, 1.902, -0.935],
                },
            ],
            0,
        )
        .expect("water")
    }

    /// `molecule` with coordinate `dof` displaced by `h` (bohr).
    fn displaced(molecule: &Molecule, dof: usize, h: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[dof / 3].position[dof % 3] += h;
        Molecule::new(atoms, 0).expect("displaced molecule")
    }

    fn unit_direction(nat: usize, dof: usize) -> Direction {
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[dof / 3][dof % 3] = 1.0;
        Direction::Cartesian(pattern)
    }

    /// The production reference of one sector's value (the SCC breakdown at
    /// the converged density; the assembly for the classical pieces).
    fn sector_reference(
        name: &str,
        density: &Matrix,
        state: &ElectronicState,
        breakdown: &crate::integrals::GeneratedSccFockBreakdown,
        point: &crate::calculator::CalculationResult,
    ) -> f64 {
        let overlap = state.overlap.as_ref().expect("S");
        let weighted = crate::hessian::hessian_energy_weighted_density(state)
            .expect("W")
            .expect("W");
        match name {
            "h0" => density
                .trace_product(state.h0_hamiltonian.as_ref().expect("H0"))
                .expect("shape"),
            "overlap.pulay" => -weighted.trace_product(overlap).expect("shape"),
            "acp" => term(breakdown, "acp").expect("acp term"),
            "charge.second" => {
                term(breakdown, "charge.second").expect("charge.second")
                    + term(breakdown, "charge.second_reference").unwrap_or(0.0)
            }
            "charge.repulsion" => term(breakdown, "charge.repulsion").expect("charge.repulsion"),
            "charge.d4" => term(breakdown, "charge.d4").expect("charge.d4"),
            "dispersion.atm" => point.energy.dispersion,
            "exchange.direct" => term(breakdown, "unified_kfock").expect("unified_kfock"),
            "aes_mult" => term(breakdown, "aes").expect("aes"),
            "h0_anisotropy" => density
                .trace_product(state.h0_anisotropy.as_ref().expect("H_aniso"))
                .expect("shape"),
            "external_field" => point.energy.external_field,
            other => term(breakdown, other).unwrap_or_else(|| panic!("no term {other}")),
        }
    }

    /// The generic frozen-energy engine gate M0: on a MOLECULE every sector's VALUE is the production
    /// energy of that sector (the SCC breakdown at the converged density, the
    /// assembly for the classical pieces) — the molecular branches of the
    /// charge / third-order / exchange / anisotropy sectors and the
    /// home-image reduction of the rest, measured against production.
    #[test]
    fn molecular_frozen_functional_reproduces_the_production_energy_sector_by_sector() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = scf();
        let (mut generated, density) = converged(&calculator, &molecule, &options);
        let breakdown = generated
            .scc_potential
            .nonlinear_energy_fock_breakdown(&density)
            .expect("breakdown");
        let point = calculator
            .calculate(&molecule, &generated.electronic_state)
            .expect("assembly");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("molecular frozen context");
        assert!(context.is_molecular());
        let nat = molecule.len();
        let dirs = JetDirections::new(vec![unit_direction(nat, 0)], 1).expect("dirs");
        let geometry = context.seed().seed::<1, 1, 2>(&dirs).expect("table seed");
        let frozen = context.on_seed(&geometry).expect("frozen functional");
        let state = &generated.electronic_state;
        let mut worst = 0.0_f64;
        let mut checked = 0usize;
        for sector in &frozen.sectors {
            let value = sector.energy.value();
            let reference = sector_reference(sector.name, &density, state, &breakdown, &point);
            let error = (value - reference).abs();
            let scale = reference.abs().max(1.0e-6);
            eprintln!(
                "MOLECULAR FROZEN value {:<22} jet {value:+.12e} production {reference:+.12e} \
                 err {error:.2e}",
                sector.name
            );
            assert!(
                error <= 1.0e-12 * scale,
                "sector {}: Jet value {value:.12e} vs production {reference:.12e}",
                sector.name
            );
            worst = worst.max(error / scale);
            checked += 1;
        }
        eprintln!("MOLECULAR FROZEN value gate: {checked} sectors, worst relative {worst:.3e}");
        assert!(checked >= 10, "only {checked} sectors checked");
        let pulay = frozen
            .sectors
            .iter()
            .find(|sector| sector.name == "overlap.pulay")
            .map(|sector| sector.energy.value())
            .expect("the Pulay sector");
        let energy_only = frozen.total.value() - pulay;
        let expected = point.energy.total() - point.energy.increment;
        eprintln!(
            "MOLECULAR FROZEN total (energy sectors) {energy_only:+.12e} vs production \
             {expected:+.12e}"
        );
        assert!((energy_only - expected).abs() <= 1.0e-11 * expected.abs().max(1.0));
    }

    /// The generic frozen-energy engine gate M1: the first derivative of the frozen Lagrangian at the
    /// converged `(P, W)` is the production analytic gradient (the frozen
    /// functional is `E[P; R] − Tr[W(S(R) − 1)]`, stationary in `P` at
    /// convergence, so its explicit geometry derivative IS `dE/dR`). One
    /// order-1 Route-A seed per coordinate.
    #[test]
    fn molecular_frozen_first_derivative_is_the_production_gradient() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = scf();
        let (generated, density) = converged(&calculator, &molecule, &options);
        let point = calculator
            .calculate(&molecule, &generated.electronic_state)
            .expect("assembly");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("molecular frozen context");
        let nat = molecule.len();
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for dof in 0..3 * nat {
            let dirs = JetDirections::new(vec![unit_direction(nat, dof)], 1).expect("dirs");
            let geometry = context
                .seed()
                .seed_route_a::<1, 1, 2>(&dirs)
                .expect("Route-A seed");
            let frozen = context.on_seed(&geometry).expect("frozen functional");
            let jet = frozen.total.derivative(&[1]).expect("first derivative");
            let reference = point.gradient[dof / 3][dof % 3];
            scale = scale.max(reference.abs());
            worst = worst.max((jet - reference).abs());
            eprintln!("MOLECULAR FROZEN dE/dR[{dof}] jet {jet:+.12e} production {reference:+.12e}");
        }
        eprintln!("MOLECULAR FROZEN gradient gate: worst |Δ| {worst:.3e} (scale {scale:.3e})");
        assert!(scale > 1.0e-3, "vacuous gradient gate: scale {scale:.3e}");
        // The SCF is converged to 1e-11 Eh / 1e-9 in the density; the
        // gradient inherits the density residual linearly.
        assert!(
            worst <= 1.0e-8,
            "frozen dE/dR vs production gradient {worst:.3e}"
        );
    }

    /// The generic frozen-energy engine gate M2: the second derivatives of the frozen functional against
    /// TWO references — (i) a Richardson-arbitrated central difference, over
    /// the second coordinate, of the fixed-`(P, W)` FIRST derivative (the
    /// functional on the table seed at displaced geometries with the
    /// reference density and energy-weighted density injected through
    /// `gather_with_weighted`; gate M1 showed that first derivative IS the
    /// production gradient to 5.6e-16) and (ii) the production frozen-density
    /// Hessian (`hessian::frozen_density_hessian`, analytic on a molecule
    /// under default physics). The Jet second derivative is held to the
    /// arbitrated difference at 1e-10 of the Hessian scale; the production
    /// frozen Hessian deviation from that difference is MEASURED, printed and
    /// held at 1e-7 relative — the first run of this gate found it at 1.07e-8
    /// relative (2.3e-9 Eh/bohr² on a 0.22 scale), i.e. the production frozen
    /// Hessian, not the Jet, is the side that is off at that level (recorded
    /// in the CHANGELOG; the acceptance gate of the full analytic Hessian
    /// is 2e-5 Eh/bohr², far above it).
    #[test]
    fn molecular_frozen_second_derivatives_are_the_frozen_hessian() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = scf();
        let (generated, density) = converged(&calculator, &molecule, &options);
        let weighted = crate::hessian::hessian_energy_weighted_density(&generated.electronic_state)
            .expect("W")
            .expect("W");
        let hessian = crate::hessian::frozen_density_hessian(
            &calculator,
            &molecule,
            &options,
            &generated.electronic_state,
            1.0e-4,
        )
        .expect("frozen Hessian");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("molecular frozen context");
        let nat = molecule.len();
        let scale = (0..3 * nat)
            .flat_map(|a| (0..3 * nat).map(move |b| (a, b)))
            .map(|(a, b)| hessian.matrix[(a, b)].abs())
            .fold(0.0, f64::max);
        // The fixed-(P, W) first derivative along `a` at the geometry
        // displaced by `h` along `b`.
        let first_at = |a: usize, b: usize, h: f64| -> f64 {
            let moved = displaced(&molecule, b, h);
            let moved_state = calculator
                .generate_scf_state(&moved, options.clone())
                .expect("displaced SCF (tables only; the density is injected)");
            let context = FrozenContext::gather_with_weighted(
                &calculator,
                &moved,
                &options,
                &moved_state,
                &density,
                weighted.clone(),
            )
            .expect("fixed-(P, W) context");
            let dirs = JetDirections::new(vec![unit_direction(nat, a)], 1).expect("dirs");
            let geometry = context.seed().seed::<1, 1, 2>(&dirs).expect("table seed");
            let frozen = context.on_seed(&geometry).expect("frozen functional");
            frozen.total.derivative(&[1]).expect("first derivative")
        };
        let mut worst_jet = 0.0_f64;
        let mut worst_production = 0.0_f64;
        let mut worst_ratio_deviation = 0.0_f64;
        for (a, b) in [(0usize, 4usize), (5, 6), (1, 8)] {
            let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 2)
                .expect("dirs");
            let geometry = context.seed().seed::<2, 2, 6>(&dirs).expect("table seed");
            let frozen = context.on_seed(&geometry).expect("frozen functional");
            for (alpha, i, j) in [([1u8, 1], a, b), ([2, 0], a, a), ([0, 2], b, b)] {
                let jet = frozen.total.derivative(&alpha).expect("second derivative");
                let production = hessian.matrix[(i, j)];
                let h = 4.0e-3;
                let fd = |h: f64| (first_at(i, j, h) - first_at(i, j, -h)) / (2.0 * h);
                let (d1, d2) = (fd(h), fd(0.5 * h));
                let richardson = (4.0 * d2 - d1) / 3.0;
                let ratio = (jet - d1).abs() / (jet - d2).abs().max(1.0e-300);
                if (jet - d1).abs() > 1.0e-11 * scale {
                    worst_ratio_deviation = worst_ratio_deviation.max((ratio - 4.0).abs());
                }
                worst_jet = worst_jet.max((jet - richardson).abs());
                worst_production = worst_production.max((production - richardson).abs());
                eprintln!(
                    "MOLECULAR FROZEN d²E/dR{i}dR{j} jet {jet:+.12e} frozen Hessian \
                     {production:+.12e} Richardson FD {richardson:+.12e} (ratio {ratio:.3})"
                );
            }
        }
        eprintln!(
            "MOLECULAR FROZEN Hessian gate: Jet vs Richardson FD {worst_jet:.3e}, production \
             frozen Hessian vs Richardson FD {worst_production:.3e} (scale {scale:.3e}, worst \
             |ratio − 4| {worst_ratio_deviation:.3})"
        );
        assert!(scale > 1.0e-2);
        assert!(
            worst_ratio_deviation <= 0.5,
            "the FD error does not fall as O(h²): |ratio − 4| = {worst_ratio_deviation:.3}"
        );
        assert!(
            worst_jet <= 1.0e-10 * scale,
            "Jet second derivative vs the arbitrated fixed-(P, W) difference {worst_jet:.3e}"
        );
        assert!(
            worst_production <= 1.0e-7 * scale,
            "the production frozen Hessian vs the arbitrated difference {worst_production:.3e}"
        );
    }

    /// The generic frozen-energy engine gate M3: the THIRD derivative of the frozen functional — a
    /// `Jet<3, 3, 20>` Route-A seed — against a Richardson-arbitrated central
    /// difference, over the third coordinate, of the fixed-`(P, W)` second
    /// derivative (the same functional on the table seed at displaced
    /// geometries with the reference density and energy-weighted density
    /// injected, `gather_with_weighted`). design §1.6(e): ratio in [3.5, 4.5],
    /// 1e-6 relative to the tensor's scale. This is the object the analytic
    /// cubic force constants read as `E^{(RRR)}_frozen`.
    #[test]
    fn molecular_frozen_third_derivative_matches_richardson_of_the_second() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = scf();
        let (generated, density) = converged(&calculator, &molecule, &options);
        let weighted = crate::hessian::hessian_energy_weighted_density(&generated.electronic_state)
            .expect("W")
            .expect("W");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("molecular frozen context");
        let nat = molecule.len();
        let (a, b, c) = (0usize, 4usize, 8usize);
        let dirs = JetDirections::new(
            vec![
                unit_direction(nat, a),
                unit_direction(nat, b),
                unit_direction(nat, c),
            ],
            3,
        )
        .expect("dirs");
        let geometry = context
            .seed()
            .seed_route_a::<3, 3, 20>(&dirs)
            .expect("Route-A order-3 seed");
        let frozen = context
            .on_seed(&geometry)
            .expect("order-3 frozen functional");
        let third: Vec<(&str, f64)> = frozen
            .sectors
            .iter()
            .map(|sector| {
                (
                    sector.name,
                    sector.energy.derivative(&[1, 1, 1]).expect("third"),
                )
            })
            .collect();
        let total_third = frozen.total.derivative(&[1, 1, 1]).expect("third");
        let second_at = |h: f64| -> Vec<f64> {
            let moved = displaced(&molecule, c, h);
            let moved_state = calculator
                .generate_scf_state(&moved, options.clone())
                .expect("displaced SCF (tables only; the density is injected)");
            let context = FrozenContext::gather_with_weighted(
                &calculator,
                &moved,
                &options,
                &moved_state,
                &density,
                weighted.clone(),
            )
            .expect("fixed-(P, W) context");
            let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 2)
                .expect("dirs");
            let geometry = context.seed().seed::<2, 2, 6>(&dirs).expect("table seed");
            let frozen = context.on_seed(&geometry).expect("frozen functional");
            let mut out: Vec<f64> = frozen
                .sectors
                .iter()
                .map(|sector| sector.energy.derivative(&[1, 1]).expect("second"))
                .collect();
            out.push(frozen.total.derivative(&[1, 1]).expect("second"));
            out
        };
        let fd = |h: f64| -> Vec<f64> {
            let (p, m) = (second_at(h), second_at(-h));
            p.iter()
                .zip(m.iter())
                .map(|(p, m)| (p - m) / (2.0 * h))
                .collect()
        };
        let h = 4.0e-3;
        let (d1, d2) = (fd(h), fd(0.5 * h));
        let n = third.len();
        assert_eq!(d1.len(), n + 1);
        let scale = total_third
            .abs()
            .max(third.iter().map(|(_, t)| t.abs()).fold(0.0, f64::max));
        let mut worst_h = 0.0_f64;
        let mut worst_h2 = 0.0_f64;
        let mut worst_richardson = 0.0_f64;
        for (k, (name, t)) in third.iter().enumerate() {
            let e1 = (t - d1[k]).abs();
            let e2 = (t - d2[k]).abs();
            let r = (t - (4.0 * d2[k] - d1[k]) / 3.0).abs();
            eprintln!(
                "MOLECULAR FROZEN d³E {name:<22} jet {t:+.9e} FD(h) {:+.9e} FD(h/2) {:+.9e} \
                 richardson err {r:.2e}",
                d1[k], d2[k]
            );
            worst_h = worst_h.max(e1);
            worst_h2 = worst_h2.max(e2);
            worst_richardson = worst_richardson.max(r);
        }
        let total_r = (total_third - (4.0 * d2[n] - d1[n]) / 3.0).abs();
        let ratio = worst_h / worst_h2.max(1.0e-300);
        eprintln!(
            "MOLECULAR FROZEN third-derivative gate (O_x, H1_y, H2_z): total {total_third:+.9e}, \
             scale {scale:.3e}, FD error at h / h/2 = {worst_h:.3e} / {worst_h2:.3e} (ratio \
             {ratio:.3}), vs Richardson {worst_richardson:.3e} (total {total_r:.3e})"
        );
        assert!(
            scale > 1.0e-4,
            "vacuous third-derivative gate: scale {scale:.3e}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "third-derivative Richardson ratio {ratio:.3} outside [3.5, 4.5]"
        );
        assert!(
            worst_richardson <= 1.0e-6 * scale && total_r <= 1.0e-6 * scale,
            "third derivative vs Richardson-extrapolated FD {worst_richardson:.3e} / {total_r:.3e} \
             > 1e-6 × {scale:.3e}"
        );
    }

    /// A deterministic symmetric AO matrix (a density direction), scaled to
    /// the converged density's size.
    fn symmetric_direction(nao: usize, seed: u64, scale: f64) -> Matrix {
        let mut state = seed;
        let mut next = || {
            // xorshift64*: deterministic, no crate dependency.
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut x = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in i..nao {
                let v = scale * next();
                x[(i, j)] = v;
                x[(j, i)] = v;
            }
        }
        x
    }

    /// The generic frozen-energy engine gate M4 (the density Jet): the mixed density / geometry Taylor
    /// coefficients of the frozen functional against three production
    /// objects — `(1_s, 1_u)` is the SCC kernel `⟨X, K[Y]⟩`
    /// (`cpscf_analytic_kernel_apply`), `(1_a, 1_s)` is `Tr(X F^{(a)}_frozen)`
    /// (the analytic `F_R` column of `hessian::fock_geometry`), and
    /// `(1_a, 1_s, 1_u)` is `⟨X, F^{(a)}_P[Y]⟩` (the nuclear frozen-Fock derivatives frozen-kernel Jet
    /// engine `response::kernel_jet`). Symmetric directions `X`, `Y`; every
    /// comparison relative to the object's own scale at 1e-9 (three routes,
    /// three accumulation orders).
    #[test]
    fn molecular_frozen_density_coefficients_match_the_kernel_and_the_fock_geometry() {
        use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
        use crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for;
        use crate::response::kernel_jet::FrozenKernelJet;
        let calculator = calculator();
        let molecule = distorted_water();
        let options = scf();
        let (mut generated, density) = converged(&calculator, &molecule, &options);
        let nao = density.nrows();
        let nat = molecule.len();
        let scale = density.max_abs();
        let x = symmetric_direction(nao, 0x9E37_79B9_7F4A_7C15, 0.3 * scale);
        let y = symmetric_direction(nao, 0xD1B5_4A32_D192_ED03, 0.2 * scale);
        let a = 4usize;
        // (i) the production kernel action, BEFORE the context borrows the
        // state (the kernel apply needs the potential mutably).
        let kernel_y = {
            let state = &generated.electronic_state;
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, &y)
                .expect("kernel apply")
        };
        // The frozen functional on (t_a, s, u).
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("molecular frozen context");
        let dirs = JetDirections::new(
            vec![
                unit_direction(nat, a),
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
        let density_jet = context
            .density_jet::<3, 3, 20>(&[(1, &x), (2, &y)])
            .expect("density Jet");
        let frozen = context
            .on_seed_with_density(&geometry, &density_jet)
            .expect("frozen functional over the density Jet");
        // (i) the kernel: ⟨X, K[Y]⟩.
        let kernel_reference = x.trace_product(&kernel_y).expect("shape");
        let kernel_jet = frozen.total.derivative(&[0, 1, 1]).expect("(0,1,1)");
        eprintln!(
            "MOLECULAR FROZEN density gate ⟨X, K[Y]⟩: jet {kernel_jet:+.12e} production \
             {kernel_reference:+.12e}"
        );
        assert!(kernel_reference.abs() > 1.0e-6, "vacuous kernel gate");
        assert!(
            (kernel_jet - kernel_reference).abs() <= 1.0e-9 * kernel_reference.abs(),
            "⟨X, K[Y]⟩: jet {kernel_jet:+.12e} vs production {kernel_reference:+.12e}"
        );
        // (ii) the frozen Fock geometry column: Tr(X F^{(a)}_frozen).
        let f_r = analytic_fock_geometry_derivatives_for(
            &calculator,
            &molecule,
            &options,
            &generated,
            &density,
            &[a],
        )
        .expect("F_R column")
        .remove(0);
        let fr_reference = x.trace_product(&f_r).expect("shape");
        let fr_jet = frozen.total.derivative(&[1, 1, 0]).expect("(1,1,0)");
        eprintln!(
            "MOLECULAR FROZEN density gate Tr(X F^(a)_frozen): jet {fr_jet:+.12e} production \
             {fr_reference:+.12e}"
        );
        assert!(fr_reference.abs() > 1.0e-6, "vacuous F_R gate");
        assert!(
            (fr_jet - fr_reference).abs() <= 1.0e-9 * fr_reference.abs(),
            "Tr(X F^(a)_frozen): jet {fr_jet:+.12e} vs production {fr_reference:+.12e}"
        );
        // (iii) the density-differentiated frozen Fock: ⟨X, F^{(a)}_P[Y]⟩.
        let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
        let mut dir_a = vec![[0.0; 3]; nat];
        dir_a[a / 3][a % 3] = 1.0;
        let zero = vec![[0.0; 3]; nat];
        let fock_p = engine
            .fock_p_directions(&dir_a, &zero, &y)
            .expect("F^(a)_P[Y]");
        let fp_matrix = fock_p.derivative([1, 0]).expect("[1,0] block");
        let fp_reference = x.trace_product(fp_matrix).expect("shape");
        let fp_jet = frozen.total.derivative(&[1, 1, 1]).expect("(1,1,1)");
        eprintln!(
            "MOLECULAR FROZEN density gate ⟨X, F^(a)_P[Y]⟩: jet {fp_jet:+.12e} kernel_jet \
             {fp_reference:+.12e}"
        );
        assert!(fp_reference.abs() > 1.0e-8, "vacuous F_P gate");
        assert!(
            (fp_jet - fp_reference).abs() <= 1.0e-9 * fp_reference.abs(),
            "⟨X, F^(a)_P[Y]⟩: jet {fp_jet:+.12e} vs kernel_jet {fp_reference:+.12e}"
        );
        // The value slot is untouched by the density directions.
        let value_plain = context
            .on_seed(&geometry)
            .expect("frozen functional")
            .total
            .value();
        assert_eq!(frozen.total.value().to_bits(), value_plain.to_bits());
    }

    /// The open-shell frozen-kernel engine, the open-shell frozen functional on a distorted NH₂ radical:
    /// (a) the spin sector is the production spin energy and the exchange
    /// sector is `2 Σ_σ E^R[P^σ]` from the production components, and the
    /// energy sectors sum to the production total; (b) its first derivative
    /// is the production UHF gradient (stationarity in both spin densities
    /// at the converged `(P^α, P^β, W)`); (c) its second density derivative
    /// over per-spin directions is the UCPHF kernel,
    /// `Σ_σ Tr(X_σ K_σ[Y])` with the production `ucphf_analytic_kernel_apply`.
    #[test]
    fn open_shell_frozen_functional_is_the_production_uhf_energy_gradient_and_kernel() {
        use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
        let calculator = calculator();
        let atom = |z: u8, position: [f64; 3]| crate::molecule::Atom {
            atomic_number: z,
            position,
        };
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                atom(7, [0.02, 0.03, 0.05]),
                atom(1, [1.52, 1.21, -0.10]),
                atom(1, [-1.55, 1.15, 0.20]),
            ],
            0,
            2,
        )
        .expect("NH2 radical");
        let options = scf();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("UHF SCF");
        let (alpha, beta) = {
            let state = &generated.electronic_state;
            (
                state.alpha_density.clone().expect("alpha density"),
                state.beta_density.clone().expect("beta density"),
            )
        };
        let mut total = alpha.clone();
        total.add_assign(&beta).expect("shape");
        let point = calculator
            .calculate(&molecule, &generated.electronic_state)
            .expect("UHF assembly");
        let nat = molecule.len();
        let nao = total.nrows();
        // Production references that need the potential mutably, first.
        let spin_reference = generated
            .scc_potential
            .spin_energy_and_fock(&alpha, &beta)
            .expect("spin energy")
            .map(|(energy, _, _, _)| energy)
            .expect("the spin term is active on a doublet");
        let exchange_reference = {
            let variables = generated
                .scc_potential
                .scc_variables_from_density(&total)
                .expect("SCC variables");
            let component = |density: &Matrix| -> f64 {
                generated
                    .scc_potential
                    .unified_exchange_components(density, &variables.shell_charges)
                    .expect("unified exchange")
                    .expect("the unified exchange is active")
                    .energy
            };
            2.0 * (component(&alpha) + component(&beta))
        };
        let scale = total.max_abs();
        let x_alpha = symmetric_direction(nao, 0x2545_F491_4F6C_DD1D, 0.3 * scale);
        let x_beta = symmetric_direction(nao, 0x9E37_79B9_7F4A_7C15, 0.2 * scale);
        let y_alpha = symmetric_direction(nao, 0xD1B5_4A32_D192_ED03, 0.25 * scale);
        let y_beta = symmetric_direction(nao, 0x5851_F42D_4C95_7F2D, 0.15 * scale);
        let (kernel_alpha, kernel_beta) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            &alpha,
            &beta,
            &y_alpha,
            &y_beta,
        )
        .expect("UCPHF kernel apply");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &total)
            .expect("open-shell frozen context");
        // (a) the values.
        let dirs = JetDirections::new(vec![unit_direction(nat, 0)], 1).expect("dirs");
        let geometry = context.seed().seed::<1, 1, 2>(&dirs).expect("table seed");
        let frozen = context
            .on_seed(&geometry)
            .expect("open-shell frozen functional");
        let sector = |name: &str| -> f64 {
            frozen
                .sectors
                .iter()
                .find(|sector| sector.name == name)
                .map(|sector| sector.energy.value())
                .unwrap_or_else(|| panic!("no sector {name}"))
        };
        let spin_value = sector("spin");
        let exchange_value = sector("exchange.direct");
        eprintln!(
            "OPEN-SHELL FROZEN spin {spin_value:+.12e} vs production {spin_reference:+.12e}; \
             exchange {exchange_value:+.12e} vs 2ΣE^R[P^σ] {exchange_reference:+.12e}"
        );
        assert!(spin_reference.abs() > 1.0e-6, "vacuous spin gate");
        assert!((spin_value - spin_reference).abs() <= 1.0e-12 * spin_reference.abs());
        assert!((exchange_value - exchange_reference).abs() <= 1.0e-12 * exchange_reference.abs());
        let energy_only = frozen.total.value() - sector("overlap.pulay");
        let expected = point.energy.total() - point.energy.increment;
        eprintln!(
            "OPEN-SHELL FROZEN total (energy sectors) {energy_only:+.12e} vs production {expected:+.12e}"
        );
        assert!((energy_only - expected).abs() <= 1.0e-11 * expected.abs().max(1.0));
        // (b) the gradient.
        let mut worst = 0.0_f64;
        let mut largest = 0.0_f64;
        for coordinate in 0..3 * nat {
            let dirs = JetDirections::new(vec![unit_direction(nat, coordinate)], 1).expect("dirs");
            let geometry = context
                .seed()
                .seed_route_a::<1, 1, 2>(&dirs)
                .expect("Route-A seed");
            let derivative = context
                .on_seed(&geometry)
                .expect("frozen functional")
                .total
                .derivative(&[1])
                .expect("(1)");
            let reference = point.gradient[coordinate / 3][coordinate % 3];
            worst = worst.max((derivative - reference).abs());
            largest = largest.max(reference.abs());
        }
        eprintln!("OPEN-SHELL FROZEN gradient: worst {worst:.3e} on scale {largest:.3e}");
        assert!(largest > 1.0e-3, "vacuous gradient gate");
        assert!(
            worst <= 1.0e-9 * largest,
            "open-shell frozen first derivative vs the UHF gradient: {worst:.3e}"
        );
        // (c) the UCPHF kernel.
        let dirs = JetDirections::new(
            vec![Direction::Field([0.0; 3]), Direction::Field([0.0; 3])],
            2,
        )
        .expect("dirs");
        let geometry = context
            .seed()
            .seed_route_a::<2, 2, 6>(&dirs)
            .expect("Route-A seed");
        let (alpha_jet, beta_jet) = context
            .spin_density_jets::<2, 2, 6>(&[(0, &x_alpha, &x_beta), (1, &y_alpha, &y_beta)])
            .expect("spin density Jets");
        let frozen = context
            .on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)
            .expect("frozen functional over the spin density Jets");
        let kernel_jet = frozen.total.derivative(&[1, 1]).expect("(1,1)");
        let kernel_reference = x_alpha.trace_product(&kernel_alpha).expect("shape")
            + x_beta.trace_product(&kernel_beta).expect("shape");
        eprintln!(
            "OPEN-SHELL FROZEN kernel Σ_σ⟨X_σ, K_σ[Y]⟩: jet {kernel_jet:+.12e} production \
             {kernel_reference:+.12e}"
        );
        assert!(kernel_reference.abs() > 1.0e-6, "vacuous kernel gate");
        assert!(
            (kernel_jet - kernel_reference).abs() <= 1.0e-9 * kernel_reference.abs(),
            "open-shell frozen kernel vs UCPHF: jet {kernel_jet:+.12e} production {kernel_reference:+.12e}"
        );
        // A total-density direction is refused on an open shell.
        let x_total = symmetric_direction(nao, 0x1234_5678_9ABC_DEF1, 0.1 * scale);
        let total_jet = context
            .density_jet::<2, 2, 6>(&[(0, &x_total)])
            .expect("density Jet");
        assert!(context.on_seed_with_density(&geometry, &total_jet).is_err());
    }

    /// The uniform-field sector on a molecule at a finite applied field: (a)
    /// its VALUE is the production `external_field` term; (b) its first
    /// field derivative is `−μ·f` with the production dipole (Mulliken plus
    /// AES); (c) it is exactly linear in the field; (d) its `(F, s)` density
    /// coefficient is `Tr(X h_F)` with the production field Fock; (e) its
    /// `(F, R_a)` coefficient at fixed `P` is the closed form
    /// `−q_ref,A f_axis + Tr(P Σ_α f_α F^{(F_α R_a)})` with the production
    /// mixed field-geometry frozen Fock — the identity the hyper-Raman and
    /// electrostriction tuples rest on. Every reference is a production
    /// object at the same state; nothing is finite-differenced.
    #[test]
    fn molecular_frozen_field_sector_is_the_production_field_term() {
        use crate::response::perturbation::MixedFieldGeometry;
        let calculator = calculator();
        let molecule = distorted_water();
        let mut options = scf();
        options.electric_field = Some([0.002, -0.0015, 0.001]);
        let (mut generated, density) = converged(&calculator, &molecule, &options);
        let point = calculator
            .calculate(&molecule, &generated.electronic_state)
            .expect("assembly");
        let nat = molecule.len();
        let nao = density.nrows();
        let a = 4usize;
        let f = [0.3, -0.7, 0.5];
        let mixed = MixedFieldGeometry::build(&calculator, &molecule, &options, &mut generated)
            .expect("the mixed (F, R) frozen Fock table");
        let h_f = generated
            .scc_potential
            .field_coupling_fock_shared(f)
            .expect("the field Fock along f");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("molecular frozen context at a finite field");
        let scale = density.max_abs();
        let x = symmetric_direction(nao, 0x5851_F42D_4C95_7F2D, 0.3 * scale);
        let dirs = JetDirections::new(
            vec![
                Direction::Field(f),
                unit_direction(nat, a),
                Direction::Field([0.0; 3]),
            ],
            2,
        )
        .expect("dirs");
        let geometry = context
            .seed()
            .seed_route_a::<3, 2, 10>(&dirs)
            .expect("Route-A seed with a field leg");
        let density_jet = context
            .density_jet::<3, 2, 10>(&[(2, &x)])
            .expect("density Jet");
        let frozen = context
            .on_seed_with_density(&geometry, &density_jet)
            .expect("frozen functional with the field sector");
        let sector = frozen
            .sectors
            .iter()
            .find(|sector| sector.name == "external_field")
            .expect("the external_field sector");
        // (a) the value.
        let value = sector.energy.value();
        let reference = point.energy.external_field;
        eprintln!(
            "MOLECULAR FROZEN field sector value: jet {value:+.12e} production {reference:+.12e}"
        );
        assert!(reference.abs() > 1.0e-8, "vacuous field value gate");
        assert!((value - reference).abs() <= 1.0e-12 * reference.abs());
        // (b) −μ·f with the production dipole.
        let mu = point
            .dipole
            .expect("this fixture is molecular, so it has a length-gauge dipole");
        let dipole_reference = -(mu[0] * f[0] + mu[1] * f[1] + mu[2] * f[2]);
        let dipole_jet = sector.energy.derivative(&[1, 0, 0]).expect("(1,0,0)");
        eprintln!(
            "MOLECULAR FROZEN field sector −μ·f: jet {dipole_jet:+.12e} production \
             {dipole_reference:+.12e}"
        );
        assert!(dipole_reference.abs() > 1.0e-4, "vacuous dipole gate");
        assert!((dipole_jet - dipole_reference).abs() <= 1.0e-10 * dipole_reference.abs());
        // (c) exactly linear in the field.
        let quadratic = sector.energy.derivative(&[2, 0, 0]).expect("(2,0,0)");
        assert_eq!(quadratic, 0.0, "the field sector is linear in F");
        // (d) the density coefficient is the production field Fock.
        let fock_reference = x.trace_product(&h_f).expect("shape");
        let fock_jet = sector.energy.derivative(&[1, 0, 1]).expect("(1,0,1)");
        eprintln!(
            "MOLECULAR FROZEN field sector Tr(X h_F): jet {fock_jet:+.12e} production \
             {fock_reference:+.12e}"
        );
        assert!(fock_reference.abs() > 1.0e-6, "vacuous field Fock gate");
        assert!((fock_jet - fock_reference).abs() <= 1.0e-10 * fock_reference.abs());
        // (e) the mixed (F, R_a) coefficient at fixed P.
        let potential = &generated.scc_potential;
        let reference_charge: f64 = potential
            .shell_atoms
            .iter()
            .zip(potential.reference_shell_populations.iter())
            .filter(|(atom, _)| **atom == a / 3)
            .map(|(_, &population)| population)
            .sum();
        let mut mixed_fock = Matrix::zeros(nao, nao);
        for axis in 0..3 {
            mixed_fock
                .add_scaled_assign(mixed.column(axis, a).expect("mixed column"), f[axis])
                .expect("shape");
        }
        let mixed_reference =
            -reference_charge * f[a % 3] + density.trace_product(&mixed_fock).expect("shape");
        let mixed_jet = sector.energy.derivative(&[1, 1, 0]).expect("(1,1,0)");
        eprintln!(
            "MOLECULAR FROZEN field sector (F, R_a): jet {mixed_jet:+.12e} production \
             {mixed_reference:+.12e}"
        );
        assert!(mixed_reference.abs() > 1.0e-6, "vacuous mixed (F, R) gate");
        assert!((mixed_jet - mixed_reference).abs() <= 1.0e-9 * mixed_reference.abs());
        // Without a field leg and without a base field there is no sector.
        let mut plain = scf();
        plain.electric_field = None;
        let (plain_generated, plain_density) = converged(&calculator, &molecule, &plain);
        let plain_context = FrozenContext::gather(
            &calculator,
            &molecule,
            &plain,
            &plain_generated,
            &plain_density,
        )
        .expect("field-free context");
        let plain_dirs = JetDirections::new(vec![unit_direction(nat, a)], 1).expect("dirs");
        let plain_geometry = plain_context
            .seed()
            .seed::<1, 1, 2>(&plain_dirs)
            .expect("table seed");
        let plain_frozen = plain_context
            .on_seed(&plain_geometry)
            .expect("frozen functional");
        assert!(
            plain_frozen
                .sectors
                .iter()
                .all(|sector| sector.name != "external_field"),
            "a field-free functional carries no field sector"
        );
    }

    /// Gate 1: every sector's VALUE is the production energy of that sector
    /// (the SCC breakdown at the converged density, the assembly for the
    /// classical pieces), and the sector list is the ledger's active set.
    #[test]
    fn frozen_functional_reproduces_the_production_energy_sector_by_sector() {
        let calculator = calculator();
        let crystal = distorted_nacl();
        let options = scf();
        let (mut generated, density) = converged(&calculator, &crystal, &options);
        let breakdown = generated
            .scc_potential
            .nonlinear_energy_fock_breakdown(&density)
            .expect("breakdown");
        let point = calculator
            .calculate(&crystal, &generated.electronic_state)
            .expect("assembly");
        let frozen = frozen_strain_second_derivative_for_state(
            &calculator,
            &crystal,
            &options,
            &generated,
            &density,
            StrainBasis::Engineering,
            false,
        )
        .expect("frozen functional");
        let state = &generated.electronic_state;
        let overlap = state.overlap.as_ref().expect("S");
        let weighted = crate::hessian::hessian_energy_weighted_density(state)
            .expect("W")
            .expect("W");
        let mut worst = 0.0_f64;
        let mut checked = 0usize;
        for (name, value, _, _) in &frozen.sector_pure {
            let reference = match *name {
                "h0" => density
                    .trace_product(state.h0_hamiltonian.as_ref().expect("H0"))
                    .expect("shape"),
                // `state.overlap` is the SHIFTED metric (`cycle_build` adds
                // `overlap_diagonal_shift·I`, `1e-8` by default), and so is
                // the `S` every production energy below was evaluated with.
                // The frozen functional carries the same constant
                // (`FrozenContext::overlap_shift`), so this reference is the
                // production object verbatim — no allowance is made for the
                // shift on either side. Before the Jet carried it the gap here
                // was exactly `shift·Tr[W] = −3.72e-8` (Jet
                // `3.577525071256e0` against `3.577525108499e0`).
                "overlap.pulay" => -weighted.trace_product(overlap).expect("shape"),
                "acp" => term(&breakdown, "acp").expect("acp term"),
                "charge.second" => {
                    term(&breakdown, "charge.second").expect("charge.second")
                        + term(&breakdown, "charge.second_reference").unwrap_or(0.0)
                }
                "charge.repulsion" => {
                    let scc = term(&breakdown, "charge.repulsion").expect("charge.repulsion");
                    assert!(
                        (scc - point.energy.repulsion).abs() <= 1.0e-10 * scc.abs().max(1.0),
                        "SCC and assembly repulsion differ: {scc:.12e} vs {:.12e}",
                        point.energy.repulsion
                    );
                    scc
                }
                "charge.d4" => term(&breakdown, "charge.d4").expect("charge.d4"),
                "dispersion.atm" => point.energy.dispersion,
                "exchange.direct" => term(&breakdown, "unified_kfock").expect("unified_kfock"),
                "aes_mult" => term(&breakdown, "aes").expect("aes"),
                "h0_anisotropy" => density
                    .trace_product(state.h0_anisotropy.as_ref().expect("H_aniso"))
                    .expect("shape"),
                other => term(&breakdown, other).unwrap_or_else(|| panic!("no term {other}")),
            };
            let error = (value - reference).abs();
            let scale = reference.abs().max(1.0e-6);
            eprintln!(
                "FROZEN value {name:<22} jet {value:+.12e} production {reference:+.12e} err {error:.2e}"
            );
            // TIGHTENED from `1e-9` once the frozen functional started
            // evaluating the production METRIC (`FrozenContext::overlap_shift`)
            // rather than the bare overlap fold. MEASURED here: the worst
            // relative deviation over all 13 sectors is `2.183e-14`, i.e. the
            // summation-order round-off of two different assemblies of the
            // same sum, and four sectors agree bit for bit. The bound is that
            // measurement with two orders of headroom; the direction of travel
            // is DOWN. (Before the metric fix, `overlap.pulay` was off by
            // `shift·Tr[W] = −3.72e-8` and `charge.first_onsite` by `2.39e-8`
            // through the Mulliken chain `q_sh = q_ref − Tr_sh(P S)`.)
            assert!(
                error <= 1.0e-12 * scale,
                "sector {name}: Jet value {value:.12e} vs production {reference:.12e}"
            );
            worst = worst.max(error / scale);
            checked += 1;
        }
        eprintln!("FROZEN value gate: {checked} sectors, worst relative {worst:.3e}");
        assert!(checked >= 12, "only {checked} sectors checked");
        // Sum: the ENERGY sectors are the production total minus the constant
        // increment. `overlap.pulay` is NOT one of them — the frozen object is
        // the Lagrangian `L = E[P; λ] − Tr[W(S(λ) − 1)]` (module header), and
        // `−Tr[W S]` is its constraint leg, which the production energy
        // breakdown has no term for. Summing it in was what made
        // `frozen.value` miss the production energy by exactly the Pulay
        // value: MEASURED `−2.077606359723e0` against `−5.655131468222e0`,
        // a gap of `3.577525108499e0` = the `overlap.pulay` sector to every
        // digit.
        let pulay = frozen
            .sector_pure
            .iter()
            .find(|(name, ..)| *name == "overlap.pulay")
            .map(|(_, value, ..)| *value)
            .expect("the Pulay sector");
        let energy_only = frozen.value - pulay;
        let expected = point.energy.total() - point.energy.increment;
        eprintln!(
            "FROZEN total (energy sectors) {energy_only:+.12e} vs production {expected:+.12e}; \
             Lagrangian value {:+.12e}, Pulay leg {pulay:+.12e}",
            frozen.value
        );
        assert!(
            (energy_only - expected).abs() <= 1.0e-12 * expected.abs().max(1.0),
            "the frozen energy sectors do not sum to the production energy: {energy_only:.12e} \
             vs {expected:.12e}"
        );
        // ... and `frozen.value` is that sum plus the constraint leg, so the
        // published total is the Lagrangian and nothing has been dropped.
        let assembled: f64 = frozen.sector_pure.iter().map(|(_, value, ..)| *value).sum();
        assert!(
            (frozen.value - assembled).abs() <= 1.0e-12 * assembled.abs().max(1.0),
            "the published total is not the sum of the sectors it reports"
        );
        // The ledger and the assembly agree on the active set.
        let ledger = frozen_strain_second_ledger(&options);
        for name in &frozen.sectors {
            if *name == "dispersion.atm" {
                continue; // reported with `charge.d4` in the ledger
            }
            let entry = ledger
                .iter()
                .find(|s| s.name == *name)
                .unwrap_or_else(|| panic!("ledger does not know {name}"));
            assert!(
                entry.active && entry.covered,
                "{name} must be active and covered"
            );
        }
        for entry in ledger.iter().filter(|s| s.active) {
            let produced = frozen.sectors.contains(&entry.name)
                || (entry.name == "exchange.vsh" && frozen.sectors.contains(&"exchange.direct"))
                || (entry.name == "charge.aes" && frozen.sectors.contains(&"aes_mult"))
                || (entry.name == "charge.first_offsite"
                    && !frozen.sectors.contains(&"charge.first_offsite")
                    && !generated.scc_potential.include_first_order_offsite);
            assert!(
                produced,
                "ledger sector {} active but not assembled",
                entry.name
            );
        }
    }

    /// Gate 2: the frozen FIRST derivative is the analytic stress `V σ`
    /// (Hellmann–Feynman at the SCF solution), every Voigt component.
    #[test]
    fn frozen_first_derivative_is_the_analytic_stress() {
        let calculator = calculator();
        let crystal = distorted_nacl();
        let options = scf();
        let (generated, density) = converged(&calculator, &crystal, &options);
        let frozen = frozen_strain_second_derivative_for_state(
            &calculator,
            &crystal,
            &options,
            &generated,
            &density,
            StrainBasis::Engineering,
            false,
        )
        .expect("frozen functional");
        let volume = crystal.cell().expect("cell").volume();
        let stress = crate::calculator::periodic_analytic_stress(&calculator, &crystal, &options)
            .expect("stress");
        let reference = stress_to_voigt(&stress);
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for voigt in 0..6 {
            let expected = volume * reference[voigt];
            let got = frozen.first[voigt];
            eprintln!("FROZEN first v{voigt}: jet {got:+.12e} stress·V {expected:+.12e}");
            worst = worst.max((got - expected).abs());
            scale = scale.max(expected.abs());
        }
        eprintln!("FROZEN first-derivative gate: worst {worst:.3e} against scale {scale:.3e}");
        assert!(scale > 1.0e-3, "vacuous stress ({scale:.3e})");
        assert!(
            worst <= 1.0e-8 * scale,
            "frozen gradient is not the stress: {worst:.3e}"
        );
    }

    /// Gate 3: the PURE second-derivative block, sector by sector, against
    /// Richardson-arbitrated central differences of the sector's own Jet first
    /// derivative over strained probes evaluated with the reference `P`, `W`
    /// (no SCF anywhere in the reference). The image sets, screens and Ewald
    /// splitting are re-decided on every probe, which is exactly the
    /// convention the analytic stress gates use.
    ///
    /// # The probes are seeded in the REFERENCE frame, and that is the whole
    /// story of this gate
    ///
    /// A probe re-seeds the Jet AT its own geometry, so its six Voigt
    /// directions are strains applied FROM the deformed cell. With the probe
    /// at `F₁ = 1 + a E^{(J)}` the deformation a probe direction `ε` realises
    /// is the COMPOSED `(1 + b ε)F₁`, so the gradient reported along `ε` is
    /// `Σ_ab Ψ'_ab (ε F₁)_ab`. Keeping the naive `ε = E^{(I)}` gives
    ///
    /// ```text
    ///     g_I(a) = Σ_ab Ψ'_ab E^{(I)}_ab + a Σ_ab Ψ'_ab (E^{(I)}E^{(J)})_ab
    /// ```
    ///
    /// whose central difference carries the second term whole — a
    /// FIRST-derivative-sized offset on a second derivative
    /// ([`frame_composition_term`]), 40 % of the value on the diagonal.
    ///
    /// The probes here seed `ε^{(I)} = E^{(I)}F₁⁻¹`
    /// ([`reference_frame_directions`]) instead, whose composed tangent is
    /// `E^{(I)}` EXACTLY at every amplitude. Nothing is corrected after the
    /// fact, and that matters: the obvious correction cannot be built from the
    /// probe's Voigt gradient at all. Six SYMMETRIC directions determine only
    /// sym(`Ψ'`), while `E^{(I)}E^{(J)}` carries an antisymmetric part whenever
    /// the two do not commute, and the frozen functional's `Ψ'` is NOT
    /// symmetric — it holds the AO density matrix fixed while the geometry
    /// turns, so rotation invariance is broken
    /// ([`rotation_generator_directions`]). MEASURED with `voigt_j = 0` on
    /// this fixture, the subtract-the-symmetric-reconstruction route left
    /// `h0 [4][0]` at `−9.303e-5 / −9.207e-5 / −8.963e-5` for
    /// `h = 1e-3 / 5e-4 / 2.5e-4` — FLAT in `h`, therefore invisible to a
    /// Richardson extrapolation that assumes `O(h²)` — against an
    /// antisymmetric leak `Σ_ab asym(Ψ')_ab (E^{(4)}E^{(0)})_ab` of
    /// `−8.964e-5`; `overlap.pulay [4][0]` left `+1.838e-4 / +1.833e-4 /
    /// +1.824e-4` against a leak of `+1.824e-4`. The leak IS the residual. The
    /// reparametrised probes leave `−3.41e-6 / −2.44e-6 / +2.07e-9` on the
    /// same entry.
    #[test]
    fn frozen_pure_second_derivative_matches_finite_differences_sector_by_sector() {
        let calculator = calculator();
        let crystal = distorted_nacl();
        let options = scf();
        let (generated, density) = converged(&calculator, &crystal, &options);
        let basis = StrainBasis::Engineering;
        let ctx = FrozenContext::gather(&calculator, &crystal, &options, &generated, &density)
            .expect("context");
        let base = ctx.pure_strain(basis).expect("base");
        // The antisymmetric half of `∂Ψ/∂F` at the reference. It is NOT part
        // of the reference — the reparametrised probes never need it — only of
        // the frame PREDICTION that gives this gate its teeth below.
        let antisymmetric = ctx
            .pure_strain_in(&rotation_generator_directions())
            .expect("rotation-generator seed");
        // `h = 2.5e-4`, a quarter of the `1e-3` this gate used while it was
        // correcting the composed frame, and the choice is MEASURED on both
        // sides.
        //
        // Truncation says smaller is better: on the worst entry (`h0 [0][0]`)
        // the reparametrised probes leave `2.065e-5 / 9.442e-6 / 9.579e-7` at
        // `1e-3 / 5e-4 / 2.5e-4`.
        //
        // The reference's own SMOOTHNESS says how much smaller. Each probe
        // re-decides its image sets, screens and Ewald splitting at ITS OWN
        // geometry (design §1.4(e), module header), so probe ↦ frozen energy is
        // piecewise smooth, and the pieces are visible: somewhere in
        // `(2.5e-4, 5e-4]` a C⁰ image truncation is crossed on this fixture.
        // `dispersion.atm [0][0]` shows it undisguised — with `h = 5e-4` the
        // pair was `FD(h) = 1.090853340e-2` against
        // `FD(h/2) = 1.029064146e-2`, a `6.2e-4` spread on a `1e-2` value,
        // while the analytic value `1.029064066e-2` IS the `h/2` sample to
        // `8e-10`. Below `2.5e-4` no such crossing is reached: the whole
        // `h0` / `overlap.pulay` / `acp` block lands at `~1e-8` there against
        // `~1e-6` one step up. The witness below is what keeps this a
        // measurement and not a lucky choice — it fails on the spread rather
        // than extrapolating it away.
        let h = 2.5e-4;
        let mut worst_total = 0.0_f64;
        // The widest `|FD(h) − FD(h/2)|` — the convergence witness below.
        let mut worst_spread = 0.0_f64;
        // How far the naive (probe-frame) seed would move the reference — the
        // non-vacuity measure of this gate.
        let mut frame_effect = 0.0_f64;
        // How well the frame term PREDICTS that displacement.
        let mut worst_prediction = 0.0_f64;
        // One normal and two shears (one of them mixing x and y): every
        // sector's column against 4 probes each — the full 6 × 4 sweep is
        // 2.5× the cost for no new kind of coefficient.
        for voigt_j in [0usize, 3, 5] {
            let strained = |amplitude: f64| -> Molecule {
                let strain = voigt_strain_in(basis, voigt_j, amplitude).expect("strain");
                strained_molecule(&crystal, &strain).expect("probe")
            };
            let framed = |amplitude: f64| -> FrozenEnergy<StrainJet> {
                FrozenContext::gather(
                    &calculator,
                    &strained(amplitude),
                    &options,
                    &generated,
                    &density,
                )
                .expect("probe context")
                .pure_strain_in(&reference_frame_directions(basis, voigt_j, amplitude))
                .expect("probe functional")
            };
            let plus = framed(h);
            let minus = framed(-h);
            let plus_half = framed(0.5 * h);
            let minus_half = framed(-0.5 * h);
            // The NAIVE seed — the probe's OWN Voigt directions — for one
            // column only. Two extra evaluations, and they are what stops this
            // gate from being a tautology: they measure the displacement the
            // reparametrisation removes, against the closed form that predicts
            // it.
            let naive = (voigt_j == 0).then(|| {
                let probe = |amplitude: f64| {
                    frozen_energy_on_probe(
                        &calculator,
                        &strained(amplitude),
                        &options,
                        &generated,
                        &density,
                        basis,
                    )
                    .expect("naive probe")
                };
                (probe(h), probe(-h))
            });
            for (s, sector) in base.sectors.iter().enumerate() {
                let analytic = sector.energy.hessian();
                let name = sector.name;
                let fd = |sample: &FrozenEnergy<StrainJet>, i: usize| {
                    sample.sectors[s].energy.gradient()[i]
                };
                let anti = antisymmetric.sectors[s].energy.gradient();
                for voigt_i in 0..6 {
                    let d_h = (fd(&plus, voigt_i) - fd(&minus, voigt_i)) / (2.0 * h);
                    let d_half = (fd(&plus_half, voigt_i) - fd(&minus_half, voigt_i)) / h;
                    let extrapolated = (4.0 * d_half - d_h) / 3.0;
                    let value = analytic[voigt_i][voigt_j];
                    let error = (value - extrapolated).abs();
                    // WHAT THIS BOUND IS. The reference is a Richardson pair of
                    // central differences of a Jet gradient, so it carries the
                    // finite difference's own truncation and nothing else — the
                    // frame is exact now, not corrected. MEASURED worst entry
                    // over the three columns and every sector: see the
                    // `worst absolute` line this test prints. The bound is that
                    // measurement rounded up, and it TIGHTENED from the `5e-5`
                    // that stood while the residual was unexplained.
                    let tolerance = 2.0e-5 * value.abs().max(1.0);
                    // THE CONVERGENCE WITNESS. Richardson is only meaningful
                    // when the two samples obey the `O(h²)` law it assumes, in
                    // which case `FD(h) − FD(h/2) = 3·(error of FD(h/2))` and
                    // the spread is bounded by the tolerance itself. A probe
                    // that crossed a C⁰ image truncation between `h/2` and `h`
                    // violates that by orders of magnitude, and the
                    // extrapolation then AVERAGES A DISCONTINUITY instead of
                    // removing a truncation — MEASURED at `h = 5e-4`,
                    // `dispersion.atm [0][0]` spread `6.2e-4` on a `1e-2`
                    // value while its `h/2` sample was right to `8e-10`. This
                    // asserts the spread, so that failure mode is a loud test
                    // failure and not a silently wrong reference.
                    let spread = (d_h - d_half).abs();
                    assert!(
                        spread <= 8.0 * tolerance,
                        "sector {name} [{voigt_i}][{voigt_j}]: the two finite differences are \
                         {spread:.9e} apart (h: {d_h:.9e}, h/2: {d_half:.9e}), far more than an \
                         O(h²) pair can be — the probe reference crossed one of its own \
                         fixed-set boundaries between h/2 and h, so the Richardson value is an \
                         average of two different functions"
                    );
                    if error > tolerance {
                        eprintln!(
                            "FROZEN pure FD MISMATCH {name} [{voigt_i}][{voigt_j}]: analytic \
                             {value:+.9e} FD(h) {d_h:+.9e} FD(h/2) {d_half:+.9e} Richardson \
                             {extrapolated:+.9e} | gap {:+.9e}",
                            extrapolated - value
                        );
                    }
                    assert!(
                        error <= tolerance,
                        "sector {name} [{voigt_i}][{voigt_j}]: analytic {value:.9e} vs Richardson FD \
                         {extrapolated:.9e} (h: {d_h:.9e}, h/2: {d_half:.9e})"
                    );
                    worst_total = worst_total.max(error);
                    worst_spread = worst_spread.max(spread);
                    // NON-VACUITY, and the teeth of this gate. The naive
                    // probe-frame seed lands
                    // `Σ_ab Ψ'_ab (E^{(I)}E^{(J)})_ab` away, and that closed
                    // form is evaluated here from the reference Jet's own
                    // gradients (six symmetric + three antisymmetric
                    // directions = the whole nine-component `∂Ψ/∂F`). Two
                    // things have to hold: the displacement is LARGE compared
                    // with the residual above (so a regression that seeded the
                    // probe frame, or an analytic Hessian that drifted into it,
                    // fails the assert above), and it is PREDICTED, not merely
                    // observed (so the frame story is a derivation and not a
                    // fitted offset). If `hessian()` returned zeros the first
                    // assert fails on a `3.5e-1`-scale value; if the
                    // reparametrisation were dropped it fails by
                    // `frame_effect`.
                    if let Some((naive_plus, naive_minus)) = &naive {
                        let naive_d = (naive_plus.sectors[s].energy.gradient()[voigt_i]
                            - naive_minus.sectors[s].energy.gradient()[voigt_i])
                            / (2.0 * h);
                        let predicted = frame_composition_term(
                            basis,
                            &sector.energy.gradient(),
                            &[anti[0], anti[1], anti[2]],
                            voigt_i,
                            voigt_j,
                        );
                        frame_effect = frame_effect.max(predicted.abs());
                        worst_prediction = worst_prediction.max((naive_d - d_h - predicted).abs());
                    }
                }
            }
        }
        eprintln!(
            "FROZEN pure second-derivative FD gate: worst absolute {worst_total:.3e} Eh, widest \
             FD spread {worst_spread:.3e} Eh, naive probe-frame displacement up to \
             {frame_effect:.3e} Eh predicted to {worst_prediction:.3e} Eh"
        );
        assert!(
            base.total.hessian()[0][0].abs() > 1.0e-2,
            "vacuous frozen block"
        );
        assert!(
            frame_effect > 100.0 * worst_total,
            "the probe-frame displacement is only {frame_effect:.3e} Eh against a residual of \
             {worst_total:.3e}: either the probes stopped re-seeding at the deformed cell (in \
             which case there is nothing left for the reparametrisation to fix) or the fixture \
             no longer carries a stress, and in both cases the agreement above proves nothing"
        );
        assert!(
            worst_prediction <= 1.0e-5,
            "the closed-form frame term misses the measured probe-frame displacement by \
             {worst_prediction:.3e} Eh, so the composition relation \
             `g_I(a) = Σ_ab Ψ'_ab (E^(I)(1 + a E^(J)))_ab` is not what the probes do"
        );
    }

    /// Every entry of the grouped mixed block is the entry its own
    /// one-coordinate, one-strain Jet holds.
    #[test]
    fn the_mixed_block_holds_every_single_coordinate_and_strain_entry() {
        let calculator = calculator();
        let crystal = distorted_nacl();
        let options = scf();
        let (generated, density) = converged(&calculator, &crystal, &options);
        let ctx = FrozenContext::gather(&calculator, &crystal, &options, &generated, &density)
            .expect("context");
        // The tensor basis differs from the engineering one in the shears.
        let basis = StrainBasis::Tensor;
        let block = ctx
            .mixed_block(basis, |geometry| ctx.frozen_energy(geometry, ReciprocalPhase::General))
            .expect("mixed block");
        assert_eq!(block.len(), 3 * crystal.len());
        for (dof, row) in block.iter().enumerate() {
            for (voigt, &value) in row.iter().enumerate() {
                let single = ctx.mixed(basis, dof, voigt).expect("mixed").total.hessian()[0][1];
                assert!(
                    (value - single).abs() <= 1.0e-11,
                    "[{dof}][{voigt}]: {value:e} vs {single:e}"
                );
                assert!(single.abs() > 1.0e-6, "[{dof}][{voigt}] is vacuous: {single:e}");
            }
        }
    }

    /// The moments about the right centre taken from those about the left one
    /// are the moments integrated about the right centre: every shell pair,
    /// the home image and lattice images up to the cutoff, every power and
    /// every Taylor coefficient.
    #[test]
    fn moved_moment_blocks_are_the_moments_about_the_other_centre() {
        let calculator = calculator();
        let crystal = distorted_nacl();
        let options = scf();
        let (generated, density) = converged(&calculator, &crystal, &options);
        let ctx = FrozenContext::gather(&calculator, &crystal, &options, &generated, &density)
            .expect("context");
        let mut list = Vec::new();
        for axis in 0..3 {
            let mut pattern = vec![[0.0; 3]; crystal.len()];
            pattern[1][axis] = 1.0;
            list.push(Direction::Cartesian(pattern));
        }
        for voigt in [0, 3, 5] {
            list.push(voigt_strain_direction(StrainBasis::Engineering, voigt, 1.0).expect("dir"));
        }
        let directions = JetDirections::new(list, 2).expect("directions");
        let geometry = ctx.seed.seed::<6, 2, 28>(&directions).expect("seed");
        let shells = ctx.seed.shells();
        let images = &ctx.aes.as_ref().expect("AES inputs").moment_images;
        let far = images.len() - 1;
        let mut largest_order = 0;
        let mut largest = [0.0_f64; 9];
        for (l, r) in moment_shell_pairs(shells.len()) {
            let (left, right) = (&shells[l], &shells[r]);
            largest_order = largest_order.max(left.angular_momentum + right.angular_momentum);
            let exponents = constant_exponents(&left.exponents);
            let function = ShellFunctions {
                angular_momentum: left.angular_momentum,
                center: geometry.positions[left.atom_index],
                exponents: &exponents,
                coefficients: &geometry.coefficients[l].raw,
            };
            for image in [&images[0], &images[1], &images[far / 2], &images[far]] {
                let t = translation_of(&geometry, image).expect("translation");
                let home = geometry.positions[right.atom_index];
                let centre: [StrainJet; 3] = std::array::from_fn(|axis| home[axis] + t[axis]);
                let blocks = |origin| {
                    let coefficients = &geometry.coefficients[r].raw;
                    aes_moment_blocks_jet(left, right, &function, centre, coefficients, origin)
                        .expect("blocks")
                };
                let origin = geometry.positions[left.atom_index];
                let moved = moved_moment_blocks(
                    &blocks(origin),
                    std::array::from_fn(|axis| origin[axis] - centre[axis]),
                );
                let direct = blocks(centre);
                assert_eq!(moved.len(), 9);
                for (power, (a, b)) in moved.iter().zip(&direct[1..]).enumerate() {
                    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                        for (u, v) in x.taylor_coefficients().iter().zip(y.taylor_coefficients()) {
                            largest[power] = largest[power].max(v.abs());
                            assert!((u - v).abs() <= 1.0e-11, "({l}, {r}) {power}: {u:e} {v:e}");
                        }
                    }
                }
            }
        }
        assert_eq!(largest_order, 4, "the fixture holds d shells");
        assert!(largest.iter().all(|&value| value > 0.1), "{largest:?}");
    }

    /// Gate 4: the MIXED block `∂²E_frozen/∂u∂v`, sector by sector, against
    /// central differences of the pure Jet's first derivative over Cartesian
    /// displacements at a fixed cell.
    ///
    /// # The two sides are in DIFFERENT frames, and the difference is a force
    ///
    /// The Jet's mixed seed is `r = (1+ε)r⁰ + u`, the
    /// [`MixedDerivativeFrame::PostStrainCartesian`] frame. The probes here
    /// displace a Cartesian coordinate of the UNSTRAINED cell and then let the
    /// probe's own strain seed act on the displaced geometry, i.e.
    /// `r = (1+ε)(r⁰+u)` — the [`MixedDerivativeFrame::PreStrainAffine`]
    /// frame, the one the Maxwell relation `∂(Vσ)/∂R|cell` lives in. The two
    /// differ by exactly one force-scale term (`CONV-FRAME`, theory §9):
    ///
    /// ```text
    ///     ∂²E/∂ε_ij∂u_κβ|pre = ∂²E/∂ε_ij∂u_κβ|post − δ_jβ F_κi
    /// ```
    ///
    /// so the analytic value is converted with
    /// [`MixedDerivativeFrame::affine_force_correction`] before the
    /// comparison. The force is the SECTOR's own frozen Cartesian force
    /// `F_κβ = −∂E_s/∂u_κβ`, read off the Cartesian leg of the same
    /// `Jet<2, 2, 6>` objects (three per atom, no extra SCF). MEASURED on this
    /// fixture before the conversion: `1.80e-3` (analytic `3.018e-2` against
    /// FD `3.198e-2`) — force-sized, as the rule predicts.
    #[test]
    fn frozen_mixed_second_derivative_matches_finite_differences_sector_by_sector() {
        let calculator = calculator();
        let crystal = distorted_nacl();
        let options = scf();
        let (generated, density) = converged(&calculator, &crystal, &options);
        let basis = StrainBasis::Engineering;
        let ctx = FrozenContext::gather(&calculator, &crystal, &options, &generated, &density)
            .expect("context");
        let h = 2.0e-3;
        let displaced = |dof: usize, delta: f64| -> Molecule {
            let mut atoms = crystal.atoms().to_vec();
            atoms[dof / 3].position[dof % 3] += delta;
            Molecule::new(atoms, 0)
                .expect("displaced")
                .with_cell(crystal.cell().expect("cell").clone())
        };
        // The per-sector frozen Cartesian force on one atom, `F_κβ`: the
        // Cartesian leg's first derivative of the same mixed Jet, negated.
        // A single-dof Jet carries one component, so the three-vector is three
        // `ctx.mixed` calls (Jet coefficient work only — the SCF, the density
        // and `W` are the reference state's throughout).
        let sector_forces = |kappa: usize| -> Vec<[f64; 3]> {
            let mut forces: Vec<[f64; 3]> = Vec::new();
            for beta in 0..3 {
                let jet = ctx.mixed(basis, 3 * kappa + beta, 0).expect("force Jet");
                if forces.is_empty() {
                    forces = vec![[0.0; 3]; jet.sectors.len()];
                }
                for (s, sector) in jet.sectors.iter().enumerate() {
                    forces[s][beta] = -sector.energy.gradient()[0];
                }
            }
            forces
        };
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        let mut frame_effect = 0.0_f64;
        // One dof per atom (Na x, Cl y): the mixed coefficient of every sector
        // against 4 probes each.
        for dof in [0usize, 4] {
            let forces = sector_forces(dof / 3);
            let probe = |delta: f64| -> FrozenEnergy<StrainJet> {
                frozen_energy_on_probe(
                    &calculator,
                    &displaced(dof, delta),
                    &options,
                    &generated,
                    &density,
                    basis,
                )
                .expect("probe")
            };
            let plus = probe(h);
            let minus = probe(-h);
            let plus_half = probe(0.5 * h);
            let minus_half = probe(-0.5 * h);
            for voigt in 0..6 {
                let mixed = ctx.mixed(basis, dof, voigt).expect("mixed");
                for (s, sector) in mixed.sectors.iter().enumerate() {
                    let post = sector.energy.hessian()[0][1];
                    let correction = MixedDerivativeFrame::affine_force_correction(
                        basis,
                        voigt,
                        dof % 3,
                        forces[s],
                    )
                    .expect("frame rule");
                    let value = MixedDerivativeFrame::PostStrainCartesian
                        .convert(
                            MixedDerivativeFrame::PreStrainAffine,
                            basis,
                            voigt,
                            dof % 3,
                            forces[s],
                            post,
                        )
                        .expect("frame conversion");
                    let g = |sample: &FrozenEnergy<StrainJet>| {
                        sample.sectors[s].energy.gradient()[voigt]
                    };
                    let d_h = (g(&plus) - g(&minus)) / (2.0 * h);
                    let d_half = (g(&plus_half) - g(&minus_half)) / h;
                    let extrapolated = (4.0 * d_half - d_h) / 3.0;
                    let error = (value - extrapolated).abs();
                    // TIGHTENED from `2e-6` by the frame conversion above.
                    // MEASURED once the analytic value is converted to the
                    // probes' PRE-STRAIN AFFINE frame: worst absolute residual
                    // `1.095e-9` Eh/bohr over both dofs, all six Voigt
                    // components and every sector, against a block scale of
                    // `1.875e-1` and a frame term of up to `2.039e-2`. Before
                    // the conversion the same comparison was off by `1.80e-3`
                    // (analytic `3.018e-2` against FD `3.198e-2`). The bound is
                    // that measurement with an order of headroom, and the
                    // direction of travel is DOWN.
                    let tolerance = 1.0e-8 * value.abs().max(1.0);
                    if error > tolerance {
                        eprintln!(
                            "FROZEN mixed FD MISMATCH {} dof {dof} v{voigt}: post {post:+.9e} \
                             frame {correction:+.9e} pre {value:+.9e} FD(h) {d_h:+.9e} FD(h/2) \
                             {d_half:+.9e} Richardson {extrapolated:+.9e}",
                            sector.name
                        );
                    }
                    assert!(
                        error <= tolerance,
                        "sector {} dof {dof} v{voigt}: analytic (pre-strain affine) {value:.9e} \
                         vs FD {extrapolated:.9e} (post-strain Cartesian Jet {post:.9e}, frame \
                         term {correction:.9e})",
                        sector.name
                    );
                    worst = worst.max(error);
                    scale = scale.max(value.abs());
                    frame_effect = frame_effect.max(correction.abs());
                }
            }
        }
        eprintln!(
            "FROZEN mixed second-derivative FD gate: worst absolute {worst:.3e} against scale \
             {scale:.3e}, frame term up to {frame_effect:.3e}"
        );
        assert!(scale > 1.0e-3, "vacuous mixed block ({scale:.3e})");
        // NON-VACUITY of the frame conversion: on a PRE-STRESSED fixture the
        // sector forces are large, so the correction has to move the answer by
        // orders of magnitude more than the residual it leaves. If this ever
        // held only because the forces vanished (an equilibrium fixture), the
        // agreement above would say nothing about `CONV-FRAME` at all — the
        // two frames would coincide.
        assert!(
            frame_effect > 100.0 * worst,
            "the pre/post-strain frame term moved the comparison by only {frame_effect:.3e} \
             against a residual of {worst:.3e}: the fixture has lost its forces, so this gate no \
             longer tests the frame rule"
        );
    }

    /// This thread's CPU seconds from `/proc/thread-self/stat`
    /// — the load-robust clock for a single-threaded section on a shared box.
    /// `None` off Linux.
    fn thread_cpu_seconds() -> Option<f64> {
        let stat = std::fs::read_to_string("/proc/thread-self/stat").ok()?;
        // Fields after the parenthesized command name; utime/stime are the
        // 14th/15th fields of the whole line, i.e. the 12th/13th after it.
        let rest = stat.rsplit_once(')')?.1;
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let utime: f64 = fields.get(11)?.parse().ok()?;
        let stime: f64 = fields.get(12)?.parse().ok()?;
        Some((utime + stime) / 100.0)
    }

    /// TIMING PROBE (not a gate) of ONE Route-A frozen triple — the object
    /// design §12 (the heavy-gate backlog) prices the periodic cubic, TOEC and FOEC by — in WALL and
    /// this thread's CPU seconds (the triple is single-threaded, so the CPU
    /// clock is the one a shared box cannot inflate), with the profile of that
    /// triple alone and a bit dump of its outputs so two builds can be
    /// compared value for value. `cell = false` is the identical two atoms
    /// with no lattice. Run with `--ignored --nocapture --test-threads=1`
    /// (the profiler map is process-global).
    fn probe_one_frozen_triple(cell: bool) {
        use crate::response::assembly_2np1::{nuclear_first_order_legs, restricted_system};
        use crate::response::cubic_force::{TripleDensities, triple_frozen_directions};
        let calculator = calculator();
        let h = 5.6 * ANGSTROM / 2.0;
        let pair = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.55, h, h],
                },
            ],
            0,
        )
        .expect("NaCl");
        let (label, molecule) = if cell {
            (
                "NaCl cell",
                pair.with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc")),
            )
        } else {
            ("NaCl pair", pair)
        };
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let (propagator, system) = restricted_system(&generated).expect("system");
        let (legs, _) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut generated,
            &propagator,
            &system,
            &ResponseSolverConfig::default(),
        )
        .expect("legs");
        let density = generated.electronic_state.density.clone().expect("P");
        let context = FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
            .expect("context");
        let unit = |dof: usize| {
            let mut pattern = vec![[0.0; 3]; molecule.len()];
            pattern[dof / 3][dof % 3] = 1.0;
            Direction::Cartesian(pattern)
        };
        crate::profiler::reset_profile();
        let cpu_start = thread_cpu_seconds();
        let wall_start = std::time::Instant::now();
        let parts = triple_frozen_directions(
            &context,
            [unit(0), unit(1), unit(3)],
            TripleDensities::Restricted([&legs[0].density, &legs[1].density, &legs[3].density]),
            None,
        )
        .expect("triple");
        let wall = wall_start.elapsed().as_secs_f64();
        let cpu = match (cpu_start, thread_cpu_seconds()) {
            (Some(start), Some(end)) => format!("{:.2}", end - start),
            _ => "unavailable".to_string(),
        };
        if let Some(report) = crate::profiler::format_profile_report() {
            eprintln!("---- ONE frozen triple [{label}] ----\n{report}");
        }
        let mut fold = 0xcbf2_9ce4_8422_2325u64;
        for block in &parts.s_ab {
            for value in block.data() {
                fold = (fold ^ value.to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        eprintln!(
            "FROZEN TRIPLE [{label}]: wall {wall:.2} s, thread CPU {cpu} s; e_abc {:016x} \
             w_s_abc {:016x} f_ab_trace {:016x} {:016x} {:016x} fp {:016x} {:016x} {:016x} \
             s_ab fold {fold:016x} (e_abc {:.12e})",
            parts.e_abc.to_bits(),
            parts.w_s_abc.to_bits(),
            parts.f_ab_trace[0].to_bits(),
            parts.f_ab_trace[1].to_bits(),
            parts.f_ab_trace[2].to_bits(),
            parts.fp[0].to_bits(),
            parts.fp[1].to_bits(),
            parts.fp[2].to_bits(),
            parts.e_abc
        );
        assert!(parts.e_abc.is_finite());
    }

    #[test]
    #[ignore = "timing probe; run explicitly"]
    fn timing_probe_frozen_triple_cpu_pair() {
        probe_one_frozen_triple(false);
    }

    #[test]
    #[ignore = "timing probe; run explicitly"]
    fn timing_probe_frozen_triple_cpu_cell() {
        probe_one_frozen_triple(true);
    }
}
