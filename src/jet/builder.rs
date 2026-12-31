// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The Jet-valued MATRIX BUILDER: the bridge between the genericized scalar
//! kernels of the first Jet slice–the generic overlap value path and the `f64` [`Matrix`] objects the response
//! assemblies consume (design §1.5 (the Jet matrix builder)).
//!
//! # What this module is
//! the first Jet slice–the generic overlap value path made the scalar kernels generic over [`Scalar`]: seed the
//! geometry as [`Jet`] values and a pair distance, a contracted overlap or a
//! projector-scaled block comes back carrying its whole Taylor expansion.
//! What was missing was the piece that turns "one matrix ELEMENT is a Jet"
//! into "here is `∂^α S` as an `nao × nao` matrix" — and does so without
//! materializing the 70 matrices of a full `Jet4x4` set.
//!
//! ```text
//!   SeededGeometry<J>          one J per atom coordinate / descriptor
//!            |                 (positions, lattice, CN, q_EEQ, coefficients)
//!            v
//!   JetElementBuilder<J>       per shell pair -> a block of Jets
//!            |
//!      +-----+-----------------------------+
//!      v                                   v
//!   materialize(mask)                  contract(weights)
//!   |alpha| <= 2 -> JetMatrixSet       any |alpha| -> traces, streamed
//! ```
//!
//! # The two exits, and why there are two (design §1.5 memory rule)
//! [`materialize`] writes one `nao × nao` matrix per requested multi-index.
//! At `nao = 500` that is 2 MB per matrix; a full fourth-order four-direction
//! set is 70 matrices = 140 MB **per matrix kind**, and with the ~8 kinds the
//! frozen assembly needs (`S`, `S̃`, `H0`, three moment components, the ACP
//! projector overlap, the AES interaction blocks) ~1.1 GB. design §1.5
//! therefore admits materialization only for `|α| ≤ 2` unless the caller
//! explicitly passes [`MaterializeMask::allow_full`]; everything above that is
//! a TYPED refusal, not an allocation.
//!
//! [`contract`] is the exit the 2n+1 frozen terms actually want: every
//! third- and fourth-order frozen contribution is a TRACE
//! `Σ_μν W_μν ∂^α X_μν` against `P`, `W`, `P^{(β)}` or `W^{(β)}`, so the
//! builder streams the pair blocks and accumulates the scalars, never holding
//! more than one shell-pair block at a time.
//!
//! # The accessor split (design §1.5)
//! A [`Jet`] stores TAYLOR coefficients `c_α = ∂^α f / α!`; an assembly layer
//! wants `∂^α f = α!·c_α`. Reading the wrong one is a silent factor `α!` —
//! `∂²f/∂t²` differs from `c_{2e}` by exactly 2, which is small enough to look
//! like a convergence problem and large enough to be wrong. The builder's
//! public exit is therefore `derivative` ONLY: [`JetMatrixSet::derivative`],
//! [`JetTraceSet::trace`] and [`JetMatrixSet::element`] all carry
//! [`Normalization::Derivative`], and `Jet::taylor` /
//! `Jet::taylor_coefficients` were demoted to `pub(crate)` at this stage so
//! that no assembly outside the engine can read `c_α` at all. Compliance batch
//! 12 closed the two remaining doors: the tagged read-out was one
//! `Jet::coefficient(&alpha, normalization)` that a public caller could simply
//! ask for [`Normalization::Taylor`], and `Coefficient::taylor()` handed the
//! number back. They are now `Jet::derivative_coefficient` (public) and
//! `Jet::taylor_coefficient` / `Coefficient::taylor` (`pub(crate)`), so the
//! Taylor side is UNNAMEABLE from outside rather than merely discouraged.
//!
//! # What is seeded, and to what order it is exact
//! [`SeededGeometry`] carries every leg of the chain as a Jet: the atomic
//! POSITIONS (and lattice rows), the q-vSZP basis coordination numbers, the
//! EEQ-BC basis charges, and the per-shell contraction COEFFICIENTS. The
//! integral kernels see nothing else, so a builder handed exact Jets produces
//! exact derivatives to the Jet's truncation order. The Cartesian seeding
//! helper [`CartesianOverlapSeed`] fills them from the production drivers
//! (`eeqbc2025_basis_charge_derivatives_analytic`, the basis-CN atom Hessian
//! and the q-vSZP first/second coefficient response), which are exact through
//! SECOND order — [`SeededGeometry::driver_order`] records that, and both
//! exits refuse a multi-index above it rather than returning a truncated
//! number that looks converged.
//!
//! # Bit neutrality at `T = f64` (design §1.2)
//! The block routines here are the same bodies the generic overlap value path slice validated, in the
//! same accumulation order, with the value-sparsity skip of [`Matrix::mul`]
//! deliberately absent (see `hessian::scaled_overlap_analytic::block_mul`):
//! skipping a term because a Jet entry's VALUE vanishes would drop its
//! derivative coefficients, which is exactly what an axis-parallel bond
//! produces. At `T = f64` the omission is bit-neutral (the accumulator starts
//! at `+0.0`, every term is finite, and `x + (±0.0) == x`).
//!
//! # Scope of the Jet matrix builder and the periodic Jet seed
//! * Matrix kinds: [`MatrixKind::RawOverlap`], [`MatrixKind::ScaledOverlap`],
//!   [`MatrixKind::Moment`] (a fixed [`MomentGauge::Origin`] molecularly, the
//!   AES per-pair gauges molecularly AND periodically), [`MatrixKind::H0`] and
//!   [`MatrixKind::AcpProjectorOverlap`] through the pair fold;
//!   [`MatrixKind::AesInteraction`] through its own exit [`aes_interaction`]
//!   (an atom-multipole object — energy and Fock potentials at fixed
//!   multipoles, the periodic Jet seed; see the variant docs).
//! * Directions: Cartesian, strain (molecular AND periodic), and the
//!   geometry-inert `Field` leg (whose zero tangent is a finished statement
//!   of physics for these matrix kinds, not a deferral). [`Direction::Param`]
//!   is a TYPED REFUSAL naming the parameter-direction Jet seed: design §1.3 (the parameter-direction Jet seed) has the
//!   parameters moving these very matrices through the exponents /
//!   contraction coefficients / level tables, and the `ParameterJetSeed`
//!   overlay that would carry that has not landed — so a `Param` leg would
//!   make `materialize` / `contract` return exact zeros for every
//!   `Param`-containing multi-index.
//!
//! # The periodic fold (the periodic Jet seed)
//! With a cell the builder folds every shell pair over the production image
//! set of its matrix kind, and the image CONVENTIONS are the production ones
//! rather than a rederivation:
//! * band kinds (`S`, `S̃`, `H0`): the image list of
//!   `integrals::build_periodic_band_matrices` (`lattice_translations_within`
//!   at `periodic_band_cutoff(shells)`, home first) screened per pair by the single
//!   owner `integrals::band_pair_image_included`, the RIGHT shell's centre
//!   shifted by `+T`, `left <= right`, accumulation from `+0.0` in image
//!   order — so `S_Γ` at `T = f64` is the production fold bit for bit;
//! * `H0_Γ = Σ_T f(r_T, CN_a, CN_b)·S̃(T)` per image, with the home same-shell
//!   AO diagonal overridden by the CN-shifted shell level, exactly as the
//!   band builder does it (`periodic_band.rs`, the `home_same_shell` branch).
//!   The per-image distance is `|(r_l − r_r) − T|` in that operation order;
//!   a same-atom HOME pair has the constant distance `0` (a Jet `sqrt` of an
//!   exact zero would be `NaN`, and the production value is the constant
//!   `0.0`), while a same-atom IMAGE pair carries `|T(ε)|`, which moves under
//!   strain (the self-image band coupling the periodic stress keeps) and not
//!   under a Cartesian seed (rigid motion — the Jet difference `r_a − r_a` is
//!   an exact zero, so the PP/PC "same-atom pairs contribute nothing"
//!   rule of `hessian::overlap` holds without being written down, and the CC
//!   channel survives through the coefficient Jets, as it must);
//! * the ACP projector overlap: the image list of
//!   `integrals::build_acp_projector_overlap` (`periodic_acp_cutoff`: the
//!   projector–basis screen radius with a 30-bohr floor, `GXTB_ACP_CUTOFF`
//!   overriding; a plain projector-centre-to-shifted-AO-centre distance screen, home
//!   always kept, same-atom pairs and self-images kept), AO centre shifted
//!   by `+T`, projector centre never shifted, `nproj × nao` accumulated from
//!   `+0.0`;
//! * the AES moment blocks ([`MatrixKind::Moment`] at an AES
//!   [`MomentGauge`], the periodic Jet seed): the image list of
//!   `integrals::aes_build::build_aes_moment_block_cache_periodic`
//!   (`aes_moment_image_cutoff(shells)`, the overlap-screen radius of the
//!   basis, screened per image by the
//!   distance AND `shell_pair_overlap_negligible` at `AES_SCREEN_LN_TOL`,
//!   with the production single-nearest-image fallback for a pair that
//!   survives nothing), the RIGHT shell's centre — and, for
//!   [`MomentGauge::AesPairRight`], its gauge — shifted by `+T`, and the
//!   SAME-ATOM pair folded to the half-sum of the two gauges. This is the
//!   one kind whose periodic object is NOT the band fold: production never
//!   forms a fixed-origin periodic moment, so that combination stays a typed
//!   refusal (see the variant docs).
//!
//! The image SETS are decided on the base `f64` geometry and held fixed
//! (design §1.4(e): the same fixed-set convention as the Ewald real cutoff),
//! so the fold is the exact derivative of "the matrix as production computes
//! it". The translations `T = n·A(ε)` are Jets through the seeded lattice
//! rows (`jet::seed::lattice_translation`), which is what makes a strain
//! seed deform the images while a Cartesian seed leaves them constant.
//!
//! # What the periodic seed is exact to
//! Cartesian directions on a cell keep the second-order driver tables (the
//! `RawOverlapHessianContext` drivers are periodic). Since parameter-direction frozen-Fock derivatives a
//! PURE-STRAIN direction set on a cell keeps them too: the descriptor legs are
//! seeded from the production first-order strain tables
//! (`periodic_coordination_strain_derivatives`,
//! `eeqbc2025_charge_strain_derivatives_periodic`) AND their second
//! derivatives — `periodic_coordination_strain_second_derivatives` for both
//! coordination numbers (analytic: `∂²r/∂ε∂ε` through the affine
//! `s(ε) = (1 + ε)δ`), and
//! `eeqbc2025_charge_strain_second_derivatives_periodic` for the EEQ-BC basis
//! charges, which is design §1.4(c)'s `JetLinearSolve` chain over a periodic
//! EEQ-BC assembly that now takes Jet-valued image translations
//! (`formula::eeqbc::assemble_periodic_eeqbc_system`; with `f64` translations
//! a strain seed would have been missing the lattice half of the deformation).
//! So [`SeededGeometry::driver_order`] is `2` for a pure-strain periodic seed.
//!
//! A MIXED `(R, ε)` set is `2` as well since mixed strain-displacement descriptor derivatives: the cross table
//! `∂²x/∂R_{kγ} ∂ε_{αβ}` now exists for both coordination numbers
//! (`coordination::periodic_coordination_mixed_strain_derivatives`, the
//! closed form of `∂²r/∂ε∂u` — note that SELF-IMAGE pairs contribute to the
//! strain legs and exactly ZERO to this one, because both endpoints of a
//! self-image move together under a Cartesian displacement) and for the
//! EEQ-BC basis charges
//! (`formula::eeqbc::eeqbc2025_charge_mixed_strain_derivatives_periodic`, the
//! same `JetLinearSolve` chain over a seed that carries both amplitudes at
//! once). The frame is the one `jet::seed` documents,
//! `MixedDerivativeFrame::PostStrainCartesian` (`r = (1 + ε)r⁰ + u`): a
//! consumer of a mixed coefficient owes the `CONV-FRAME` conversion, and no
//! amount of exactness in the table pays that debt for it. A strain direction
//! on a MOLECULE is the Cartesian pattern `ε·r⁰` and keeps order 2.
//!
//! All of that is about the TABLE seed. Since the periodic Jet seed the Route-A seed
//! ([`CartesianOverlapSeed::seed_route_a`]) runs on a cell too — the
//! descriptors recomputed as Jets over the production image sums instead of
//! read off tables — so a periodic seed reaches `driver_order = ORDER`
//! whatever the mix of Cartesian and strain directions, and order 3+ periodic
//! descriptor derivatives exist at all. The two seeds are each other's cross
//! gate at orders 1–2 (bit-identical values, `≤ 1e-10` relative coefficients).

use rayon::prelude::*;

use crate::error::{GxtbError, Result};
use crate::formula::DiatomicChannelScales;
use crate::formula::diatomic::{cartesian_angular_tuples, cartesian_to_spherical_transform};
use crate::formula::h0::{eht_prefactor, hamiltonian_pair_scale, shell_polynomial, wolfsberg_pair};
use crate::formula::multipole::{
    AesAtomicMultipolePotentialT, AesAtomicMultipoles,
    aes_atomic_multipole_energy_potential_periodic_jet,
    aes_atomic_multipole_energy_potential_periodic_jet_sets,
    aes_atomic_multipole_energy_potential_seeded,
};
use crate::formula::overlap::{
    CartesianGaussianPrimitiveT, ContractedGaussianT, ShellFunctions, moment_blocks_shells,
    moment_cgto, overlap_block_shells,
};
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::hessian::scaled_overlap_analytic::scaled_block_value_projector_form;
use crate::integrals::{
    GeneratedScfOptions, ShellBasis, band_pair_image_included, pair_diatomic_scales,
    periodic_band_cutoff,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;
use crate::periodic::neighbors::pair_margin_positions;
use crate::periodic::{Lattice, LatticeImage, lattice_translations_within};

/// The periodic and strain Jet seeds reciprocal-phase convention of the Ewald lift, re-exported for the
/// [`aes_interaction`] caller.
pub use crate::periodic::ewald::ReciprocalPhase;

use super::seed::{self, lattice_translation};
use super::{Coefficient, Jet, LhsOps, Normalization, Scalar};

/// One Jet variable of a build (design §1.5 names `Direction` as part of this
/// module's surface).
///
/// The enum itself lives in `crate::jet::seed`, next to the seeding it
/// parameterizes, and is re-exported here so that the design §1.5 API reads as
/// written and a builder caller has one import.
pub use super::seed::Direction;

/// Largest number of Jet variables a direction set may carry (design §1.5:
/// `dirs (≤ 6)`, the Voigt strain width).
pub const MAX_DIRECTIONS: usize = 6;

/// Degree above which [`materialize`] refuses to allocate without
/// [`MaterializeMask::allow_full`] (design §1.5).
pub const MATERIALIZE_DEGREE_LIMIT: usize = 2;

// ---------------------------------------------------------------------------
// Direction set
// ---------------------------------------------------------------------------

/// The Jet variables of one build: which [`Direction`] each variable is, and
/// to what total degree the expansion is carried (design §1.5).
///
/// `dirs.len()` is the `D` of the [`Jet`] the builder is instantiated at and
/// `order` its `ORDER`; both exits check the instantiation against this set,
/// so a `Jet2x4` handed a three-direction set is an error and not a silently
/// dropped leg.
#[derive(Clone, Debug, PartialEq)]
pub struct JetDirections {
    dirs: Vec<Direction>,
    order: usize,
}

impl JetDirections {
    /// A direction set of `dirs` carried to total degree `order`.
    ///
    /// # Errors
    /// Empty or more than [`MAX_DIRECTIONS`] directions; an `order` outside
    /// `1..=4` (the [`Jet`] truncation range).
    pub fn new(dirs: Vec<Direction>, order: usize) -> Result<Self> {
        if dirs.is_empty() || dirs.len() > MAX_DIRECTIONS {
            return Err(GxtbError::InvalidInput(format!(
                "Jet direction set: need 1..={MAX_DIRECTIONS} directions, got {}",
                dirs.len()
            )));
        }
        if order == 0 || order > 4 {
            return Err(GxtbError::InvalidInput(format!(
                "Jet direction set: the truncation order must be in 1..=4, got {order}"
            )));
        }
        Ok(Self { dirs, order })
    }

    /// The directions, in Jet-variable order.
    pub fn dirs(&self) -> &[Direction] {
        &self.dirs
    }

    /// Number of Jet variables (`D`).
    pub fn len(&self) -> usize {
        self.dirs.len()
    }

    /// Always `false`: [`JetDirections::new`] refuses an empty set. Present
    /// because a `len` without an `is_empty` is a lint, and because a caller
    /// that got a set from elsewhere should not have to know that.
    pub fn is_empty(&self) -> bool {
        self.dirs.is_empty()
    }

    /// Truncation order (`ORDER`).
    pub fn order(&self) -> usize {
        self.order
    }

    /// `true` when at least one direction moves the nuclei or the lattice.
    pub fn moves_geometry(&self) -> bool {
        self.dirs.iter().any(Direction::moves_geometry)
    }
}

// ---------------------------------------------------------------------------
// Seeded geometry
// ---------------------------------------------------------------------------

/// The Jet-valued contraction coefficients of ONE shell: the q-vSZP basis the
/// raw overlap contracts and the H0-exponent basis the scaled overlap
/// contracts (design §1.5 `coefficients`).
///
/// Both carry the geometry response of the q-vSZP dynamic contraction —
/// `c(q_EEQ, CN)` composed with the seeded drivers — which is what makes the
/// builder's first derivative equal the production `overlap_derivatives`
/// (position leg + `dcoeff/dq` leg + `dcoeff/dCN` leg) rather than only the
/// frozen-coefficient part.
#[derive(Clone, Debug, PartialEq)]
pub struct ShellCoefficients<J> {
    /// Coefficients of the q-vSZP (raw overlap) basis, one per primitive.
    pub raw: Vec<J>,
    /// Coefficients of the H0-exponent (scaled overlap) basis.
    pub h0: Vec<J>,
}

/// The PARAMETER-direction seeds a Route-A seed places on the tables the
/// matrix builder and the frozen functional read (design §1.3 (the parameter-direction Jet seed),
/// the analytic force-loss adjoint).
///
/// Every field is `None` unless a [`Direction::Param`] of that class was
/// requested, and every reader keeps its original expression verbatim in that
/// case — the `Option` is the branch, so an unseeded evaluation is unchanged
/// TERM FOR TERM rather than multiplied by a Jet `1` or offset by a Jet `0`.
///
/// The entries carry the direction the registry declares for the class:
/// ADDITIVE classes carry `t` (so the Jet derivative is `∂/∂p`) and
/// MULTIPLICATIVE ones carry `1 + t` (the log direction, `d/dt = p·∂/∂p`),
/// which is the convention [`SeededGeometry::h0_exponent_scale`] already uses.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterSeeds<J> {
    /// Per shell additive change in the third-order gamma3 parameter
    /// `γ3_s = Γ_A · K_{shell0(s)}` — the combined increment of the per-atom
    /// `hubbard_derivs` (on `Γ_A`) and the global `tb3_kshell` (on `K_l`)
    /// directions, cross term included.
    pub shell_gamma3_shift: Option<Vec<J>>,
    /// Per shell, MULTIPLICATIVE: the global `h0_kshell` on the shell's
    /// Wolfsberg entry `K_{shell0(s)}` (every shell with that `shell0` carries
    /// the same Jet). `W_ab = c·½(K_a + K_b)` is linear in the two entries, so
    /// the seeded H0 prefactor is exact at every order.
    pub shell_kshell_scale: Option<Vec<J>>,
    /// Per shell, ADDITIVE: `h0_selfenergy`.
    pub shell_level_shift: Option<Vec<J>>,
    /// Per shell, ADDITIVE on the CN SLOPE: `h0_selfenergy_cn`.
    pub shell_level_cn_shift: Option<Vec<J>>,
    /// Per shell, MULTIPLICATIVE: `shell_hubbard` on `U_s`.
    pub shell_hardness_scale: Option<Vec<J>>,
    /// Per atom, MULTIPLICATIVE: `repulsion_alpha` on `α₀`.
    pub atom_repulsion_alpha_scale: Option<Vec<J>>,
    /// Per atom, MULTIPLICATIVE: `repulsion_zeff` on `Z₀`.
    pub atom_repulsion_zeff_scale: Option<Vec<J>>,
    /// Per atom, MULTIPLICATIVE: `fock_cscale` on the BOCORR coefficient
    /// `c_A` of `coeff_AB = ½(c_A + c_B)`.
    pub atom_fock_cscale_scale: Option<Vec<J>>,
    /// Per atom, ADDITIVE: `aes_dipole_scale` on the AES dipole-kernel scale
    /// table entry `s_A`, read by [`aes_interaction`] inside the
    /// `S_mu(A) = 1 + s_A·(√(CN_A + 1e-12) − 1e-6)` chain. `S_mu` is AFFINE
    /// in `s_A`, so this seed is exact at every Jet order.
    ///
    /// ADDITIVE and not multiplicative because that is what the NN registry
    /// declares for this class; the convention is per class and is NOT
    /// inherited from whichever sibling was copied.
    pub atom_aes_dipole_scale: Option<Vec<J>>,
    /// Per atom, MULTIPLICATIVE: `hubbard` on the atomic Hubbard parameter
    /// `U_A`, read at BOTH of its sites — the charge hardness
    /// `η_s = U_A·S_{A,l}·(1 + k_cn(√CN − δ))` and the MFX exchange hardness
    /// `U^x_s = U_A·ps_fock_shell_hubbard(Z_A, l)`. Both are homogeneous of
    /// degree one in `U_A`, so this seed is exact at every Jet order.
    pub atom_hubbard_scale: Option<Vec<J>>,
    /// Per atom, ADDITIVE: `spin_scale` on the shell spin-coupling scale
    /// `scale_A`, read by the open-shell spin sector of
    /// `response::strain_frozen`. `E_spin` is linear in the coupling, so the
    /// seed is exact at every Jet order.
    pub atom_spin_scale: Option<Vec<J>>,
    /// The sum of the atomic energy increments' moves (`increment`): an energy
    /// offset, read by the frozen functional alone.
    pub energy_offset: Option<J>,
    /// How the features of an NN model's density head move with the structure.
    pub(crate) density_moves: Option<crate::nn::density::DensityMoves<J>>,
}

impl<J> Default for ParameterSeeds<J> {
    fn default() -> Self {
        Self {
            shell_gamma3_shift: None,
            shell_kshell_scale: None,
            shell_level_shift: None,
            shell_level_cn_shift: None,
            shell_hardness_scale: None,
            atom_repulsion_alpha_scale: None,
            atom_repulsion_zeff_scale: None,
            atom_fock_cscale_scale: None,
            atom_aes_dipole_scale: None,
            atom_hubbard_scale: None,
            atom_spin_scale: None,
            energy_offset: None,
            density_moves: None,
        }
    }
}

/// Everything the integral kernels read, seeded as [`Jet`] values
/// (design §1.5 `SeededGeometry<J>`).
#[derive(Clone, Debug, PartialEq)]
pub struct SeededGeometry<J> {
    /// `r_i(t)` for every atom.
    pub positions: Vec<[J; 3]>,
    /// `A_k(t)` for the three lattice rows; `None` for a molecule.
    pub lattice: Option<[[J; 3]; 3]>,
    /// The BASE `f64` cell the image sets and screens are decided on
    /// (design §1.4(e) fixed-set convention); `None` for a molecule. Always
    /// `Some` exactly when `lattice` is.
    pub cell: Option<Lattice>,
    /// Lattice image translations of the BAND fold (`S`, `S̃`, `H0`) to sum a
    /// pair over, in integer cell coordinates and in the production order
    /// (home first). A molecule carries the single home image `[0, 0, 0]`.
    /// The ACP projector overlap enumerates its own (shorter-range) set.
    pub images: Vec<[i32; 3]>,
    /// `CN_i(t)`: the q-vSZP BASIS coordination number driving the dynamic
    /// contraction (per atom).
    pub cn_basis: Vec<J>,
    /// `CN^{H0}_i(t)`: the global g-xTB erf coordination number driving the
    /// H0 shell levels (per atom). Carried for the H0 matrix kind.
    pub cn_h0: Vec<J>,
    /// `q^{EEQ}_i(t)`: the EEQ-BC basis charge driving the dynamic
    /// contraction (per atom).
    pub q_eeq: Vec<J>,
    /// Per-shell contraction coefficients, in the shell order of the
    /// `ShellBasis` slice the builder is constructed with.
    pub coefficients: Vec<ShellCoefficients<J>>,
    /// Per-shell multiplicative Jet scale on the H0-EXPONENT basis
    /// (`ShellBasis::h0_exponents`): the constant `1` everywhere except for a
    /// [`Direction::Param`] seed of the `qvszp_exponent_scale` class, where the
    /// targeted shell carries `1 + t` — the LOG direction of its scale `p`
    /// (`d/dt = p·d/dp`), so the builder's first derivative is `∂M/∂ln p`
    /// (design §1.3 (the parameter-direction Jet seed) step 1). The value slot is exactly `1`, and
    /// `x · 1` is exact, so the `f64` instantiation and every non-parameter
    /// seed are unchanged bit for bit.
    pub h0_exponent_scale: Vec<J>,
    /// Per-projector multiplicative Jet scale on the ACP projector exponents
    /// (in [`AcpProjectors::specs`] order): the constant `1`, or `1 + t` for
    /// every projector of the atom a `Direction::Param` seed of the
    /// `acp_projector_exponent` class targets (that class shifts all of an
    /// atom's projector exponents by one factor).
    pub acp_exponent_scale: Vec<J>,
    /// Highest total degree to which the DESCRIPTOR legs (`cn_*`, `q_eeq`,
    /// `coefficients`) are exact.
    ///
    /// The Jet arithmetic is exact to `ORDER` for anything it computes
    /// itself, but a leg seeded from a finite table of production
    /// derivatives is only as good as that table. Both exits refuse a
    /// requested `|α|` above this, which is the difference between "the
    /// builder cannot do this yet" and "the builder returned a truncated
    /// number that looks like a derivative".
    pub driver_order: usize,
    /// The parameter-table seeds of this direction set (the analytic force-loss adjoint); all
    /// `None` for a purely geometric seed.
    pub parameters: ParameterSeeds<J>,
    /// The uniform electric field `F(t) = Σ_d t_d f_d` over the
    /// [`Direction::Field`] legs of the seed (a.u.), `None` when no field
    /// leg carries a non-zero tangent. Its GEOMETRY tangent is zero (no
    /// nucleus moves, no matrix element the builder forms depends on it); it
    /// reaches the frozen functional's `external_field` sector
    /// (`E = −F·μ(P; R)`, `crate::response::strain_frozen`), which is its
    /// only consumer.
    pub field: Option<[J; 3]>,
}

/// The field Jet of a direction set: `Σ_d t_d f_d` over its non-zero
/// [`Direction::Field`] legs (`t_d` the Jet variable of leg `d`), `None`
/// when there is none — so a zero-tangent field leg used as a density
/// placeholder leaves the geometry field-free, as before.
fn field_jet<const D: usize, const ORDER: usize, const N: usize>(
    dirs: &JetDirections,
) -> Option<[Jet<D, ORDER, N>; 3]> {
    let mut field = [Jet::<D, ORDER, N>::constant(0.0); 3];
    let mut live = false;
    for (d, dir) in dirs.dirs().iter().enumerate() {
        if let Direction::Field(f) = dir {
            if f.iter().all(|v| *v == 0.0) {
                continue;
            }
            live = true;
            let t = Jet::<D, ORDER, N>::variable(0.0, d);
            for axis in 0..3 {
                field[axis] += t * Jet::<D, ORDER, N>::constant(f[axis]);
            }
        }
    }
    live.then_some(field)
}

impl<J: Scalar> SeededGeometry<J>
where
    f64: LhsOps<J>,
{
    /// The lattice translation `T = Σ_k n_k A_k(t)` (see
    /// `crate::jet::seed::lattice_translation`).
    ///
    /// # Errors
    /// A non-home translation without a seeded lattice.
    pub fn translation(&self, n: [i32; 3]) -> Result<[J; 3]> {
        lattice_translation(self.lattice.as_ref(), n)
    }

    /// `true` when the image list is the single home translation and there is
    /// no lattice — the molecular case (the Jet matrix builder).
    pub fn is_molecular(&self) -> bool {
        self.lattice.is_none() && self.cell.is_none() && self.images.as_slice() == [[0, 0, 0]]
    }

    /// The base `f64` positions the image screens are decided on.
    fn base_positions(&self) -> Vec<[f64; 3]> {
        self.positions
            .iter()
            .map(|r| [r[0].value(), r[1].value(), r[2].value()])
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Matrix kinds
// ---------------------------------------------------------------------------

/// The per-power spherical blocks of one AES shell pair under the two gauges,
/// `(left gauge, right gauge)`, one `(2l_a+1) × (2l_b+1)` block per requested
/// power ([`JetElementBuilder::aes_moment_pair_blocks`]).
pub type AesGaugeBlocks<J> = (Vec<Vec<Vec<J>>>, Vec<Vec<Vec<J>>>);

/// Where the Cartesian moment kind puts its GAUGE ORIGIN
/// (design §1.5; the periodic Jet seed for the two AES gauges).
///
/// The plain moment `⟨μ|(r − O)^n|ν⟩` about a fixed `O` is one operator and
/// one matrix. The AES moment blocks production consumes are NOT: every shell
/// pair carries its own gauge, on the LEFT atom or on the RIGHT one
/// (`integrals::aes_build::aes_moment_blocks_at_origin`, called twice per
/// pair), because the atomic multipoles the blocks feed are attributed to one
/// atom at a time. On a cell that per-pair gauge is the only moment object
/// that exists: the right gauge travels with the IMAGE (`r_right + T`), which
/// is what keeps the folded atomic moments translation-covariant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MomentGauge {
    /// One fixed Cartesian origin for every pair
    /// ([`JetElementBuilder::with_moment_origin`], default `[0, 0, 0]`) — the
    /// molecular moment kind of the Jet matrix builder. A typed refusal on a cell: folding a
    /// fixed-origin moment over an image set is not a matrix any consumer has.
    Origin,
    /// The AES per-pair gauge on the LEFT shell's atom (`left.center`), the
    /// `left_gauge` half of `AesShellPairMomentBlocks`.
    AesPairLeft,
    /// The AES per-pair gauge on the RIGHT shell's atom — on a cell the
    /// IMAGE-SHIFTED centre `r_right + T` of each image, the `right_gauge`
    /// half of `AesShellPairMomentBlocks`.
    AesPairRight,
}

/// Which AO matrix the builder assembles (design §1.5: `S`, `S̃`, `H0`,
/// moments, the ACP projector overlap, the AES interaction blocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixKind {
    /// `S`: the raw q-vSZP overlap.
    RawOverlap,
    /// `S̃`: the diatomic-channel-scaled (H0/EHT) overlap, built through the
    /// GAUGE-FREE projector sandwich
    /// `S̃ = S + Σ_c (k_c − 1) P_c^L S P_c^R`, which is smooth through
    /// axis-parallel bonds where the production harmonic transform's azimuth
    /// gauge is not.
    ScaledOverlap,
    /// The AO Cartesian moment `⟨μ| (r − O)^power |ν⟩` about the gauge origin
    /// `O` named by [`MomentGauge`].
    ///
    /// # The periodic fold (the periodic Jet seed)
    /// With a cell and an AES gauge the pair block is the Γ fold of
    /// `integrals::aes_build::build_aes_moment_block_cache_periodic`, rule for
    /// rule: the image set is
    /// `lattice_translations_within(cell, aes_moment_image_cutoff(shells), pair_margin)`
    /// (the basis's overlap-screen radius, `GXTB_AES_MOMENT_CUTOFF` overriding), every image
    /// screened by `separation > cutoff || shell_pair_overlap_negligible(…,
    /// AES_SCREEN_LN_TOL)` on the base geometry; the RIGHT shell's centre AND —
    /// for [`MomentGauge::AesPairRight`] — its gauge move to `r_right + T`
    /// while the left gauge stays home; a pair with NO surviving image takes
    /// the single nearest image (the production fallback, so the block
    /// structure and gauge stay exact instead of erroring); and a SAME-ATOM
    /// pair is the half-sum `½(left-gauge fold + right-gauge fold)` under
    /// BOTH gauge requests, because production stores exactly that one block
    /// (`right_gauge: None`) and its weight-1.0 consumers read it for both
    /// attributions.
    ///
    /// # What the assembled `nao × nao` matrix means
    /// [`materialize`] / [`contract`] scatter the `left ≤ right` blocks and
    /// mirror the transpose into the lower triangle, which is the production
    /// STORAGE convention and not a symmetry claim: the folded `(r, l)`
    /// left-gauge block IS the transpose of the folded `(l, r)` right-gauge
    /// block (translate the integral by `−T`; the `±T` image set is closed),
    /// so the mirrored half of an [`MomentGauge::AesPairLeft`] matrix holds
    /// the OTHER gauge. A consumer that needs one gauge per ordered pair
    /// reads [`JetElementBuilder::per_pair_block`] directly.
    Moment {
        /// Cartesian powers `(n_x, n_y, n_z)`.
        power: [usize; 3],
        /// Where the gauge origin sits.
        gauge: MomentGauge,
    },
    /// The EHT core Hamiltonian `H0_μν = f(r, CN_a, CN_b)·S̃_μν` (the periodic Jet seed):
    /// the per-image product `Σ_T f(r_T, CN_a, CN_b)·S̃(T)` with the home
    /// same-shell AO diagonal set to the CN-shifted shell level
    /// `ε_l(CN) = selfenergy − cn_shift·CN`. `f` is
    /// `eht_prefactor(ε_a, ε_b, W_ab, P_a(r), P_b(r))·pair_scale` with the
    /// levels driven by the GLOBAL g-xTB erf coordination number
    /// ([`SeededGeometry::cn_h0`], seeded from
    /// `gxtb_erf_coordination_numbers` and its atom Hessian
    /// `hessian::analytic::coordination_number_atom_hessian`) and `S̃` the
    /// projector-form scaled overlap of [`MatrixKind::ScaledOverlap`].
    H0,
    /// The ACP projector–AO overlap `B[p, μ] = ⟨p | μ⟩` (the periodic Jet seed): a
    /// RECTANGULAR `nproj × nao` matrix whose rows are the spherical
    /// components of every active projector (the production enumeration of
    /// `integrals::build_acp_projector_overlap`: atoms × `projector0 ∈ 0..4`,
    /// `l ≤ max_angular_momentum`, finite positive exponent, `|level| >
    /// 1e-14`), each a single normalized Cartesian Gaussian of unit
    /// coefficient on its atom, overlapped with the selected ACP basis
    /// (the regular q-vSZP basis by default or the H0 basis with `ACP_H0BASIS`).
    /// The overlap has no diatomic scaling or onsite branch.
    /// Only [`materialize`] / [`contract`] with a `nproj × nao` weight apply;
    /// there is no symmetric scatter.
    AcpProjectorOverlap,
    /// The AES multipole interaction (the periodic Jet seed): the Jet-valued energy
    /// `E_AES = ½ Σ_AB M_A T_AB(r, ε, CN) M_B` and Fock potentials
    /// `V_A = ∂E/∂M_A` at FIXED atomic multipoles `M = (q, μ, Θ)`, with the
    /// geometry (positions, lattice → images and Ewald) and the dipole-kernel
    /// scale chain `S_mu(CN^H0)` seeded. Production never forms `T`; it
    /// consumes `E` and `V`, so this kind is an ATOM-MULTIPOLE object (one
    /// energy, `nat` charge / `3·nat` dipole / `9·nat` quadrupole potential
    /// Jets) and not an `nao × nao` pair fold: its exit is
    /// [`aes_interaction`], and `JetElementBuilder::new` redirects there
    /// with a typed [`GxtbError::InvalidInput`] rather than folding a matrix
    /// that nothing downstream consumes. The bodies are the genericized
    /// production kernels of `formula::multipole`
    /// (`aes_pair_atomic_energy_potential<T>`, `aes_lr_pair_contract<T>`,
    /// the bare kernels, `damping_at_distance<T>`, both outer pair loops —
    /// bit-identical at `T = f64` by the `legacy` grid gate) over the periodic and strain Jet seeds
    /// Ewald lift; the image set and the Ewald α / G set are fixed on the base
    /// geometry (design §1.4(e)).
    AesInteraction,
}

impl MatrixKind {
    /// A short name for messages.
    pub fn label(self) -> &'static str {
        match self {
            Self::RawOverlap => "S (raw q-vSZP overlap)",
            Self::ScaledOverlap => "S~ (diatomic-scaled H0 overlap)",
            Self::Moment {
                gauge: MomentGauge::Origin,
                ..
            } => "AO Cartesian moment (fixed origin)",
            Self::Moment {
                gauge: MomentGauge::AesPairLeft,
                ..
            } => "AO Cartesian moment (AES left-atom gauge)",
            Self::Moment {
                gauge: MomentGauge::AesPairRight,
                ..
            } => "AO Cartesian moment (AES right-atom gauge)",
            Self::H0 => "H0 (EHT core Hamiltonian)",
            Self::AcpProjectorOverlap => "S_proj (ACP projector overlap)",
            Self::AesInteraction => "AES multipole interaction blocks",
        }
    }

    /// `Ok(())` for the kinds the Jet matrix builder/the periodic Jet seed implement; a typed refusal naming
    /// the owning stage and the exact missing bodies otherwise.
    fn ensure_supported(self, periodic: bool) -> Result<()> {
        match self {
            Self::RawOverlap | Self::ScaledOverlap | Self::H0 | Self::AcpProjectorOverlap => Ok(()),
            Self::Moment { .. } if !periodic => Ok(()),
            // The AES gauges ARE the periodic moment object (the periodic Jet seed):
            // `integrals::aes_build::build_aes_moment_block_cache_periodic`'s
            // fold, mirrored per pair (see the variant docs).
            Self::Moment {
                gauge: MomentGauge::AesPairLeft | MomentGauge::AesPairRight,
                ..
            } => Ok(()),
            // A FIXED origin, however, has no periodic meaning: the AES moment
            // blocks under PBC are built per pair at a pair-dependent gauge
            // origin (`aes_moment_blocks_at_origin` twice per pair, the
            // same-atom pair at weight ½ over the two gauges) with their own
            // image convention, so folding the plain origin moment over an
            // image set would be a matrix nothing downstream consumes.
            Self::Moment { .. } => Err(GxtbError::NotImplemented {
                feature: format!(
                    "the Jet matrix builder's {} channel on a periodic cell (a fixed gauge \
                     origin has no periodic AES consumer; the per-pair gauges \
                     MomentGauge::AesPairLeft / AesPairRight fold the production \
                     integrals::aes_build convention and ARE implemented)",
                    self.label()
                ),
                stage: "retiring the periodic finite-difference rows (design §1.3, the AES frozen block)".to_string(),
            }),
            // Not a deferral: the AES interaction IS implemented (the periodic Jet seed), as an atom-multipole object with its own exit.
            Self::AesInteraction => Err(GxtbError::InvalidInput(format!(
                "the {} are an atom-multipole object (one energy plus nat charge, 3·nat \
                 dipole and 9·nat quadrupole potential Jets at fixed multipoles), not an \
                 nao × nao pair fold: build them with `jet::builder::aes_interaction` on the \
                 seeded geometry, not through JetElementBuilder / materialize / contract",
                self.label()
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// The AES interaction exit (the periodic Jet seed)
// ---------------------------------------------------------------------------

/// The AES multipole interaction as a Jet object — the exit of
/// [`MatrixKind::AesInteraction`].
///
/// Returns the energy and the Fock potentials `(∂E/∂q_A, ∂E/∂μ_A, ∂E/∂Θ_A)`
/// of the production AES pair sum (molecular, or the periodic Nymand–Linse
/// short-range + Ewald long-range split, exactly as
/// `formula::aes_atomic_multipole_energy_potential{,_periodic}` compute them)
/// with every geometry leg a Jet: the pair vectors, the image translations
/// `n·A(ε)`, the Ewald `G`, `V` and prefactors (the periodic and strain Jet seeds lift at fixed α and fixed
/// image / G sets), and — when `dipole_scales` is given — the dipole-kernel
/// scale chain `S_mu(A) = 1 + s_A(√(CN_A + 1e-12) − 1e-6)` on the seeded
/// g-xTB erf coordination number [`SeededGeometry::cn_h0`]. The atomic
/// multipoles `(q, μ, Θ)`, the radii and the damping are held FIXED: the
/// moment chain `dM/dR|_P` (the moment integrals move) is a separate leg the
/// caller adds through the `f64` potential's linearity in `M`.
///
/// * `dipole_scales = Some(table)`: the per-atom `pa_aes_dip_scale` table
///   (`GeneratedAesMultipoleParameters::dipole_scales`); the seeded
///   `S_mu(CN)` value must reproduce the stored
///   `multipoles.dipole_kernel_scale` (an inconsistency — a seed built on a
///   different CN than the multipoles — is refused). Because the chain rides
///   the CN descriptor leg, the requested `ORDER` must not exceed
///   [`SeededGeometry::driver_order`] (a periodic strain seed is first order).
/// * `dipole_scales = None`: the stored scales are held constant (the
///   "interaction at frozen `S_mu`" object the production interaction virial
///   `aes_atomic_multipole_stress_periodic` differentiates), any `ORDER`.
///   REFUSED when the geometry carries an `aes_dipole_scale` parameter
///   direction, because freezing the scales freezes that parameter.
///
/// When the scale table is passed, the chain is rebuilt as a Jet from
/// [`SeededGeometry::cn_h0`] — so `dS_mu/dCN` rides every geometry direction
/// here, and the `Vec<f64>` the caller stored in
/// `AesAtomicMultipoles::dipole_kernel_scale` is the zeroth-order ANCHOR this
/// function checks itself against, not the channel the derivative travels
/// through. If the Route-A seed also placed `aes_dipole_scale`, the table
/// entry `s_A` becomes Jet-valued beside it and the same expression carries
/// the parameter leg, exactly (`S_mu` is affine in `s_A`).
/// * `fock_second_order_only` mirrors the production flag (it only matters
///   under the `DIAG_AES_FOCK_2ND_ONLY` diagnostic); `phase` is the periodic and strain Jet seeds
///   reciprocal-phase convention — pass [`ReciprocalPhase::StrainInvariant`]
///   only for a pure-strain seed.
///
/// # Errors
/// Multipole / atom count mismatches; a scale chain requested without the
/// seeded `cn_h0` leg, on multipoles that carry no dipole-kernel scale
/// (legacy symmetric AES), or whose seeded value disagrees with the stored
/// one; an `aes_dipole_scale` parameter seed of the wrong length, or one
/// present on a FROZEN-`S_mu` read; an `ORDER` above the descriptor
/// `driver_order` with the chain active
/// (a typed `NotImplemented` naming the descriptor stage, never a truncated
/// number); an inconsistent `lattice`/`cell` pair.
pub fn aes_interaction<const D: usize, const ORDER: usize, const N: usize>(
    geometry: &SeededGeometry<Jet<D, ORDER, N>>,
    multipoles: &AesAtomicMultipoles,
    dipole_scales: Option<&[f64]>,
    fock_second_order_only: bool,
    phase: ReciprocalPhase,
) -> Result<AesAtomicMultipolePotentialT<Jet<D, ORDER, N>>> {
    let scales = aes_dipole_kernel_scales(geometry, multipoles, dipole_scales)?;
    aes_interaction_with_scales(geometry, multipoles, &scales, fock_second_order_only, phase)
}

/// [`aes_interaction`] for SEVERAL multipole sets on one seeded geometry —
/// one potential per set, in order, each bit-identical to its
/// [`aes_interaction`] call (design §12 PERF).
///
/// On a cell whose sets agree on the dipole-kernel scales (the frozen
/// functional's Taylor-coefficient sets all carry the base set's), the image
/// set, the Jet translations, the lifted Ewald evaluator and every
/// geometry-only kernel are built once for all of them
/// (`formula::multipole::aes_atomic_multipole_energy_potential_periodic_jet_sets`);
/// otherwise each set takes the single-set route.
///
/// # Errors
/// As [`aes_interaction`], for the first set that fails.
pub(crate) fn aes_interactions<const D: usize, const ORDER: usize, const N: usize>(
    geometry: &SeededGeometry<Jet<D, ORDER, N>>,
    sets: &[&AesAtomicMultipoles],
    dipole_scales: Option<&[f64]>,
    fock_second_order_only: bool,
    phase: ReciprocalPhase,
) -> Result<Vec<AesAtomicMultipolePotentialT<Jet<D, ORDER, N>>>> {
    let scales = sets
        .iter()
        .map(|multipoles| aes_dipole_kernel_scales(geometry, multipoles, dipole_scales))
        .collect::<Result<Vec<_>>>()?;
    let shared_scales = scales.windows(2).all(|pair| {
        pair[0].len() == pair[1].len()
            && pair[0].iter().zip(pair[1].iter()).all(|(x, y)| {
                x.taylor_coefficients()
                    .iter()
                    .zip(y.taylor_coefficients().iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            })
    });
    if let (Some(rows), Some(cell), true, Some(first)) = (
        &geometry.lattice,
        &geometry.cell,
        shared_scales,
        scales.first(),
    ) {
        return aes_atomic_multipole_energy_potential_periodic_jet_sets(
            &geometry.positions,
            rows,
            cell,
            sets,
            first,
            fock_second_order_only,
            phase,
        );
    }
    sets.iter()
        .zip(scales.iter())
        .map(|(multipoles, scales)| {
            aes_interaction_with_scales(geometry, multipoles, scales, fock_second_order_only, phase)
        })
        .collect()
}

/// The single-set dispatch of [`aes_interaction`] on already-formed scales.
fn aes_interaction_with_scales<const D: usize, const ORDER: usize, const N: usize>(
    geometry: &SeededGeometry<Jet<D, ORDER, N>>,
    multipoles: &AesAtomicMultipoles,
    scales: &[Jet<D, ORDER, N>],
    fock_second_order_only: bool,
    phase: ReciprocalPhase,
) -> Result<AesAtomicMultipolePotentialT<Jet<D, ORDER, N>>> {
    match (&geometry.lattice, &geometry.cell) {
        (Some(rows), Some(cell)) => aes_atomic_multipole_energy_potential_periodic_jet(
            &geometry.positions,
            rows,
            cell,
            multipoles,
            scales,
            fock_second_order_only,
            phase,
        ),
        (None, None) => Ok(aes_atomic_multipole_energy_potential_seeded(
            &geometry.positions,
            multipoles,
            scales,
            fock_second_order_only,
        )),
        _ => Err(GxtbError::InvalidInput(
            "Jet AES interaction: a periodic seeded geometry must carry BOTH the Jet lattice rows \
             and the base f64 cell"
                .to_string(),
        )),
    }
}

/// The per-atom dipole-kernel scales [`aes_interaction`] runs its multipoles
/// with (the `S_mu(CN)` chain on the seed, or the stored scales held fixed),
/// with every consistency check of that function.
fn aes_dipole_kernel_scales<const D: usize, const ORDER: usize, const N: usize>(
    geometry: &SeededGeometry<Jet<D, ORDER, N>>,
    multipoles: &AesAtomicMultipoles,
    dipole_scales: Option<&[f64]>,
) -> Result<Vec<Jet<D, ORDER, N>>> {
    let nat = geometry.positions.len();
    if multipoles.charges.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "Jet AES interaction multipoles".to_string(),
            expected: format!("{nat} atoms"),
            actual: format!("{} charges", multipoles.charges.len()),
        });
    }
    let scales: Vec<Jet<D, ORDER, N>> = match dipole_scales {
        Some(table) => {
            if table.len() != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: "Jet AES interaction dipole-scale table".to_string(),
                    expected: format!("{nat} entries"),
                    actual: format!("{} entries", table.len()),
                });
            }
            if geometry.cn_h0.len() != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: "Jet AES interaction S_mu(CN) chain".to_string(),
                    expected: format!("{nat} seeded CN^H0 values"),
                    actual: format!(
                        "{} (the dipole-kernel scale chain rides the g-xTB erf CN leg)",
                        geometry.cn_h0.len()
                    ),
                });
            }
            let Some(stored) = &multipoles.dipole_kernel_scale else {
                return Err(GxtbError::InvalidInput(
                    "Jet AES interaction: an S_mu(CN) chain was requested but the multipoles \
                     carry no dipole-kernel scale (legacy symmetric AES, S_mu ≡ 1); pass \
                     `dipole_scales = None`"
                        .to_string(),
                ));
            };
            if ORDER > geometry.driver_order {
                return Err(GxtbError::NotImplemented {
                    feature: format!(
                        "an order-{ORDER} Jet AES interaction with the S_mu(CN) chain active from \
                         a geometry whose descriptor legs are seeded exactly only to order {} \
                         (hold the scales fixed with `dipole_scales = None` for the \
                         frozen-S_mu object)",
                        geometry.driver_order
                    ),
                    stage: "parameter-direction frozen-Fock derivatives (design §1.4(b)/(c): the MIXED (R, ε) descriptor cross table \
                            ∂²x/∂R∂ε, and the order-3/4 descriptor drivers)"
                        .to_string(),
                });
            }
            // The Route-A `aes_dipole_scale` direction, MULTIPLICATIVE on the
            // table entry `s_A`. `S_mu` is AFFINE in `s_A`, so seeding it is
            // exact at every Jet order — there is no second-order-in-`s_A`
            // term to truncate. The unseeded expression below is left byte for
            // byte as it was, so the parameter direction cannot perturb any
            // value that does not ask for it.
            let dipole_scale_seed = geometry.parameters.atom_aes_dipole_scale.as_deref();
            if let Some(seed) = dipole_scale_seed
                && seed.len() != nat
            {
                return Err(GxtbError::DimensionMismatch {
                    context: "Jet AES interaction aes_dipole_scale parameter seed".to_string(),
                    expected: format!("{nat} atoms"),
                    actual: format!("{} entries", seed.len()),
                });
            }
            let scales: Vec<Jet<D, ORDER, N>> = if crate::diagnostics::flag("DIAG_AES_NO_SMU") {
                vec![Jet::<D, ORDER, N>::constant(1.0); nat]
            } else {
                // `aes_dipole_kernel_scale_from_cn`, term by term, on the Jet CN.
                table
                    .iter()
                    .zip(geometry.cn_h0.iter())
                    .enumerate()
                    .map(|(atom, (&scale, &c))| match dipole_scale_seed {
                        // ADDITIVE on `s_A` (the registry's declaration for
                        // this class), so the seeded coefficient is
                        // `s_A + t` and its value is still exactly `s_A`,
                        // which keeps the anchor guard below satisfied.
                        Some(seed) => (seed[atom] + scale) * ((c + 1.0e-12).sqrt() - 1.0e-6) + 1.0,
                        None => 1.0 + scale * ((c + 1.0e-12).sqrt() - 1.0e-6),
                    })
                    .collect()
            };
            for (atom, (seeded, &value)) in scales.iter().zip(stored.iter()).enumerate() {
                let deviation = (seeded.value() - value).abs();
                if !(deviation <= 1.0e-12 * value.abs().max(1.0)) {
                    return Err(GxtbError::InvalidInput(format!(
                        "Jet AES interaction: the seeded S_mu(CN) of atom {atom} ({:.17e}) is not \
                         the stored dipole_kernel_scale ({value:.17e}): the seed's cn_h0 is not \
                         the coordination number these multipoles were built with",
                        seeded.value()
                    )));
                }
            }
            scales
        }
        None => {
            // A frozen-`S_mu` read holds the scales CONSTANT, which is exactly
            // what a placed `aes_dipole_scale` direction must not be: the
            // parameter IS the scale, so freezing it would return a column of
            // zeros that has the right shape and the wrong value. The two
            // requests contradict each other, so this is an error rather than
            // a silent precedence rule.
            if geometry.parameters.atom_aes_dipole_scale.is_some() {
                return Err(GxtbError::InvalidInput(
                    "Jet AES interaction: the geometry carries an `aes_dipole_scale` parameter \
                     direction, but the interaction was asked for at FROZEN `S_mu` \
                     (`dipole_scales = None`), which holds that very parameter constant — the \
                     derivative would be exactly zero with every shape intact. Pass the scale \
                     table so the `S_mu(CN, s)` chain can carry the seed"
                        .to_string(),
                ));
            }
            match &multipoles.dipole_kernel_scale {
                Some(stored) => stored
                    .iter()
                    .map(|&s| Jet::<D, ORDER, N>::constant(s))
                    .collect(),
                None => vec![Jet::<D, ORDER, N>::constant(1.0); nat],
            }
        }
    };
    Ok(scales)
}

// ---------------------------------------------------------------------------
// The periodic fold and the projector rows
// ---------------------------------------------------------------------------

/// One matrix kind's fixed image set on the base geometry (design §1.4(e)):
/// the `f64` translations the production screens are evaluated on, the
/// integer triples the Jet translations are built from, and the cutoff.
#[derive(Clone, Debug)]
struct PeriodicFold {
    images: Vec<LatticeImage>,
    cutoff: f64,
}

impl PeriodicFold {
    /// The band fold (`S`, `S̃`, `H0`): the triples the seed carries
    /// ([`SeededGeometry::images`], the production `lattice_translations_
    /// within` order) with their `f64` translations recomputed from the base
    /// cell — `Lattice::translation` is the same `translation_rows` body the
    /// enumerator calls, so the screen distances are the production ones bit
    /// for bit.
    fn band(cell: &Lattice, images: &[[i32; 3]], shells: &[ShellBasis]) -> Self {
        Self {
            images: images
                .iter()
                .map(|&n| LatticeImage {
                    n,
                    translation: cell.translation(n),
                })
                .collect(),
            cutoff: periodic_band_cutoff(shells),
        }
    }

    /// The ACP projector–AO fold: the image list of
    /// `integrals::build_acp_projector_overlap` (its `periodic_acp_cutoff` of
    /// the same projectors and shells — the projector–basis screen radius
    /// with a 30-bohr floor, `GXTB_ACP_CUTOFF` overriding — and the
    /// atom-position pair margin).
    fn acp(
        cell: &Lattice,
        base_positions: &[[f64; 3]],
        projectors: &AcpProjectors,
        shells: &[ShellBasis],
    ) -> Result<Self> {
        let cutoff = crate::integrals::periodic_acp_cutoff(
            projectors.specs.iter().map(|projector| projector.exponent),
            shells,
        );
        let images =
            lattice_translations_within(cell, cutoff, pair_margin_positions(cell, base_positions))?;
        Ok(Self { images, cutoff })
    }

    /// The AES moment fold: the image list of
    /// `integrals::aes_build::build_aes_moment_block_cache_periodic`
    /// (`aes_moment_image_cutoff` of the basis — its overlap-screen radius —
    /// and the pair margin of the SHELL centres, identical to the
    /// atom-position margin, since every shell sits on an atom and the margin
    /// reads only the fractional spread).
    fn aes_moment(cell: &Lattice, shells: &[ShellBasis]) -> Result<Self> {
        let cutoff = crate::integrals::aes_moment_image_cutoff(shells);
        let shell_centers: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
        let images =
            lattice_translations_within(cell, cutoff, pair_margin_positions(cell, &shell_centers))?;
        Ok(Self { images, cutoff })
    }
}

/// One active ACP projector: the production enumeration record of
/// `integrals::build_acp_projector_overlap` (`AcpProjectorSpec`), with the
/// row offset of its spherical components in `S_proj`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcpProjector {
    /// Atom the projector Gaussian sits on.
    pub atom_index: usize,
    /// Angular momentum `l_p`.
    pub angular: usize,
    /// Gaussian exponent (`ps_acp_exp`).
    pub exponent: f64,
    /// Projector weight (`ps_acp_level`), one per spherical row.
    pub level: f64,
    /// First row of this projector's `2l_p + 1` spherical components.
    pub row_offset: usize,
}

/// The active projectors of a geometry, in production order, with the row
/// weights of `H_ACP = S_projᵀ·diag(w)·S_proj`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AcpProjectors {
    /// The projectors, in enumeration order.
    pub specs: Vec<AcpProjector>,
    /// `w[row]`: the level of the projector owning that spherical row.
    pub weights: Vec<f64>,
}

impl AcpProjectors {
    /// The production enumeration: every atom, `projector0 ∈ 0..4`, keeping
    /// `l ≤ max_angular_momentum`, a finite positive exponent, a finite level
    /// with `|level| > 1e-14` — the filter of
    /// `integrals::build_acp_projector_overlap`, verbatim.
    pub(crate) fn enumerate(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Self {
        let view = parameters.gxtb_with_shifts(options.nn_shift_view());
        let mut specs = Vec::new();
        let mut weights = Vec::new();
        for spec in crate::integrals::active_acp_projectors(&view, molecule, options) {
            specs.push(AcpProjector {
                atom_index: spec.atom_index,
                angular: spec.angular,
                exponent: spec.exponent,
                level: spec.level,
                row_offset: weights.len(),
            });
            weights.extend(std::iter::repeat_n(spec.level, 2 * spec.angular + 1));
        }
        Self { specs, weights }
    }

    /// Total number of spherical projector rows (`nproj`).
    pub fn rows(&self) -> usize {
        self.weights.len()
    }
}

/// How a builder's pair blocks tile its matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// `nao × nao`, pairs `left <= right` over the shells, each block
    /// scattered into `(μ, ν)` AND `(ν, μ)` unless the shells coincide.
    SquareAo,
    /// `nproj × nao`, pairs `(projector, shell)`, each block scattered once.
    ProjectorRows,
}

// ---------------------------------------------------------------------------
// Generic block helpers (the reusable the generic overlap value path patterns)
// ---------------------------------------------------------------------------

/// `contracted_functions` over a generic scalar center, generic coefficients
/// AND generic exponents: since design §1.3 (the parameter-direction Jet seed) step 1 the exponents can
/// carry a parameter direction too (the H0-exponent scale, the ACP projector
/// exponent); a geometry seed passes them as constants.
pub(crate) fn contracted_functions_jet<T: Scalar>(
    angular_momentum: usize,
    center: [T; 3],
    exponents: &[T],
    coefficients: &[T],
) -> Vec<ContractedGaussianT<T>>
where
    f64: LhsOps<T>,
{
    cartesian_angular_tuples(angular_momentum)
        .into_iter()
        .map(|angular| ContractedGaussianT {
            center,
            primitives: exponents
                .iter()
                .zip(coefficients.iter())
                .map(|(&exponent, &coefficient)| CartesianGaussianPrimitiveT {
                    exponent,
                    coefficient,
                    angular,
                })
                .collect(),
        })
        .collect()
}

/// The `f64` exponent table of a shell as constants of the generic scalar.
pub(crate) fn constant_exponents<T: Scalar>(exponents: &[f64]) -> Vec<T>
where
    f64: LhsOps<T>,
{
    exponents.iter().map(|value| T::from_f64(*value)).collect()
}

/// `integrals::basis::primitive_metric` over generic exponents (design §1.3
/// (the parameter-direction Jet seed) step 1): `M_ij = ⟨g_i|g_j⟩` averaged over the Cartesian angular
/// tuples of `l`, both primitives on the SAME centre with unit coefficients.
/// Same loops, same accumulation order (`+=` from zero, then `/= n_tuples`),
/// so at `T = f64` — and in the value slot of a Jet — it is the production
/// metric bit for bit.
pub(crate) fn primitive_metric_jet<T: Scalar>(
    exponents: &[T],
    angular_momentum: usize,
    center: [f64; 3],
) -> Result<Vec<Vec<T>>>
where
    f64: LhsOps<T>,
{
    let n = exponents.len();
    let angular_tuples = cartesian_angular_tuples(angular_momentum);
    let center: [T; 3] = [
        T::from_f64(center[0]),
        T::from_f64(center[1]),
        T::from_f64(center[2]),
    ];
    let mut metric = vec![vec![T::from_f64(0.0); n]; n];
    for i in 0..n {
        for j in i..n {
            let mut value = T::from_f64(0.0);
            for angular in &angular_tuples {
                let left = CartesianGaussianPrimitiveT {
                    exponent: exponents[i],
                    coefficient: T::from_f64(1.0),
                    angular: *angular,
                };
                let right = CartesianGaussianPrimitiveT {
                    exponent: exponents[j],
                    coefficient: T::from_f64(1.0),
                    angular: *angular,
                };
                value += crate::formula::overlap::primitive_overlap(left, center, right, center)?;
            }
            value /= angular_tuples.len() as f64;
            metric[i][j] = value;
            metric[j][i] = value;
        }
    }
    Ok(metric)
}

/// The Cartesian overlap block of two contracted-function lists, in the same
/// accumulation order as `cartesian_overlap_block_derivs_wrt_a` — the
/// per-function REFERENCE the gates hold the shell-pair kernel
/// [`overlap_block_shells`] to (the builder itself calls that kernel).
#[cfg(test)]
pub(crate) fn cartesian_overlap_block_jet<T: Scalar>(
    left: &[ContractedGaussianT<T>],
    right: &[ContractedGaussianT<T>],
) -> Result<Vec<Vec<T>>>
where
    f64: LhsOps<T>,
{
    left.iter()
        .map(|l| {
            right
                .iter()
                .map(|r| crate::formula::overlap::overlap_cgto(l, r))
                .collect()
        })
        .collect()
}

/// The Cartesian moment block about `origin` with Cartesian powers `power`
/// (`pub(crate)` since strain response: the frozen strain functional folds the AES and
/// H0-anisotropy moment blocks over its own image conventions).
pub(crate) fn cartesian_moment_block_jet<T: Scalar>(
    left: &[ContractedGaussianT<T>],
    right: &[ContractedGaussianT<T>],
    origin: [T; 3],
    power: [usize; 3],
) -> Result<Vec<Vec<T>>>
where
    f64: LhsOps<T>,
{
    left.iter()
        .map(|l| {
            right
                .iter()
                .map(|r| moment_cgto(l, r, origin, power))
                .collect()
        })
        .collect()
}

/// `aᵀ · b` with a constant `f64` left factor.
pub(crate) fn mul_transpose_left<T: Scalar>(a: &Matrix, b: &[Vec<T>]) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    let rows = a.ncols();
    let inner = a.nrows();
    let cols = b.first().map_or(0, Vec::len);
    let mut out = vec![vec![T::from_f64(0.0); cols]; rows];
    for (i, out_row) in out.iter_mut().enumerate() {
        for (k, b_row) in b.iter().enumerate().take(inner) {
            let aki = a[(k, i)];
            for (slot, value) in out_row.iter_mut().zip(b_row.iter()) {
                *slot += *value * aki;
            }
        }
    }
    out
}

/// `a · b` with a constant `f64` right factor.
pub(crate) fn mul_const_right<T: Scalar>(a: &[Vec<T>], b: &Matrix) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    let cols = b.ncols();
    let inner = b.nrows();
    let mut out = vec![vec![T::from_f64(0.0); cols]; a.len()];
    for (a_row, out_row) in a.iter().zip(out.iter_mut()) {
        for (k, &aik) in a_row.iter().enumerate().take(inner) {
            for (j, slot) in out_row.iter_mut().enumerate() {
                *slot += aik * b[(k, j)];
            }
        }
    }
    out
}

/// The per-image H0 prefactor of the band fold,
/// `eht_prefactor(ε_a, ε_b, W_ab, P_a(r), P_b(r))·pair_scale` with
/// `P = shell_polynomial(shpoly_element, shpoly_shell, r, rcov_a + rcov_b)`,
/// in the exact operation order of `integrals::build_periodic_band_matrices`
/// (and of the molecular `formula::h0::build_eht_hamiltonian`); generic over
/// the scalar of the levels and the distance, bit-identical to production at
/// `T = f64` (gated in `tests`).
/// `a.covalent_radius + b.covalent_radius`, hoisted out of
/// [`h0_image_prefactor`]'s generic body (design §1.2 `LhsOps` pitfall; the same
/// hoist `formula::h0::half_wolfsberg` makes). Plain `f64` addition, so the
/// production path is unchanged bit for bit.
#[inline(always)]
fn covalent_radius_sum(a: crate::formula::EhtShell, b: crate::formula::EhtShell) -> f64 {
    a.covalent_radius + b.covalent_radius
}

/// The weights `(K_a, K_b)/(K_a + K_b)` of the seeded Wolfsberg pair factor:
/// `W_ab(t)/W_ab = (K_a s_a + K_b s_b)/(K_a + K_b)` for the multiplicative
/// `h0_kshell` seeds `s = 1 + t`, whatever the d–f enhancement (it cancels).
/// Plain `f64`, hoisted for the `LhsOps` reason [`covalent_radius_sum`] gives.
#[inline(always)]
fn kshell_pair_weights(a: crate::formula::EhtShell, b: crate::formula::EhtShell) -> (f64, f64) {
    let sum = a.wolfsberg + b.wolfsberg;
    (a.wolfsberg / sum, b.wolfsberg / sum)
}

pub(crate) fn h0_image_prefactor<T: Scalar>(
    a: crate::formula::EhtShell,
    b: crate::formula::EhtShell,
    level_a: T,
    level_b: T,
    distance: T,
) -> T
where
    f64: LhsOps<T>,
{
    // `a.covalent_radius + b.covalent_radius` cannot be written HERE: inside a
    // body carrying `where f64: LhsOps<T>`, an `f64 + f64` resolves against the
    // param-env candidate `f64: Add<T>` and fails with "expected type parameter
    // `T`, found `f64`" (design §1.2, the `LhsOps` pitfall). The fix the rule
    // prescribes -- and the one `formula::h0::half_wolfsberg` already uses for
    // the same reason -- is to do the f64 arithmetic in a NON-generic helper.
    let rcov = covalent_radius_sum(a, b);
    let polynomial_a = shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
    let polynomial_b = shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
    eht_prefactor(
        level_a,
        level_b,
        wolfsberg_pair(a, b),
        polynomial_a,
        polynomial_b,
    ) * hamiltonian_pair_scale(a, b)
}

/// One ACP projector–AO block `⟨p | μ⟩`: a single normalized Cartesian
/// Gaussian of unit coefficient per angular tuple of `l_p`
/// (`integrals::projector_cartesian_functions(center, l, ζ, 1.0)`)
/// overlapped with the contracted AO shell, then the Cartesian→spherical
/// transform — the body of `build_acp_projector_overlap`'s pair step
/// (`cartesian_overlap_block` + `spherical_overlap_from_cartesian`; the
/// spherical scale hook is the identity), generic over the scalar and
/// bit-identical at `T = f64` (gated in `tests`).
pub(crate) fn acp_projector_block<T: Scalar>(
    projector_l: usize,
    projector_exponent: T,
    projector_center: [T; 3],
    shell_l: usize,
    shell_center: [T; 3],
    shell_exponents: &[T],
    shell_coefficients: &[T],
) -> Result<Vec<Vec<T>>>
where
    f64: LhsOps<T>,
{
    let exponent = [projector_exponent];
    let unit = [T::from_f64(1.0)];
    // The shell-pair kernel: bit-identical to the per-function
    // `cartesian_overlap_block_jet` of the two contracted-function lists.
    let cart = overlap_block_shells(
        &ShellFunctions {
            angular_momentum: projector_l,
            center: projector_center,
            exponents: &exponent,
            coefficients: &unit,
        },
        &ShellFunctions {
            angular_momentum: shell_l,
            center: shell_center,
            exponents: shell_exponents,
            coefficients: shell_coefficients,
        },
    )?;
    spherical_block(&cart, projector_l, shell_l)
}

/// `spherical_overlap_from_cartesian` over a generic scalar.
pub(crate) fn spherical_block<T: Scalar>(
    cart: &[Vec<T>],
    la: usize,
    lb: usize,
) -> Result<Vec<Vec<T>>>
where
    f64: LhsOps<T>,
{
    let ta = cartesian_to_spherical_transform(la)?;
    let tb = cartesian_to_spherical_transform(lb)?;
    Ok(mul_const_right(&mul_transpose_left(&ta, cart), &tb))
}

// ---------------------------------------------------------------------------
// The element builder
// ---------------------------------------------------------------------------

/// The per-shell-pair Jet-valued element source (design §1.5
/// `JetElementBuilder<J>`).
///
/// It owns nothing: a shell list, a seeded geometry and a matrix kind. All
/// the derivative content is in the seeds; the builder only replays the
/// production contraction over them.
pub struct JetElementBuilder<'a, const D: usize, const ORDER: usize, const N: usize> {
    shells: &'a [ShellBasis],
    geometry: &'a SeededGeometry<Jet<D, ORDER, N>>,
    kind: MatrixKind,
    scales: DiatomicChannelScales,
    moment_origin: [f64; 3],
    nao: usize,
    /// The fixed image set of this kind on a cell; `None` for a molecule.
    fold: Option<PeriodicFold>,
    /// The projector rows (ACP kind only).
    projectors: AcpProjectors,
    /// The ACP AO side uses the same exponent-scaled basis as the energy.
    acp_in_h0_basis: bool,
    layout: Layout,
    /// The seed's fixed-centre blocks, when it has them (a molecule).
    statics: Option<&'a super::static_blocks::StaticBlocks>,
}

impl<'a, const D: usize, const ORDER: usize, const N: usize> JetElementBuilder<'a, D, ORDER, N> {
    /// Build over `shells` and `geometry` for one matrix `kind`.
    ///
    /// # Errors
    /// An unimplemented [`MatrixKind`] (or a moment kind on a cell); a
    /// coefficient list that does not match the shells; a shell whose atom
    /// is outside the seeded positions; a geometry whose `lattice`/`cell`
    /// pair is inconsistent; the ACP kind without projectors (an empty
    /// `nproj` would materialize a `0 × nao` matrix that looks converged);
    /// an H0 build whose `cn_h0` leg is not seeded.
    ///
    /// `pub(crate)`: `ShellBasis` is a crate-internal type, so the public
    /// entry point is [`CartesianOverlapSeed::builder`], which hides it.
    pub(crate) fn new(
        shells: &'a [ShellBasis],
        geometry: &'a SeededGeometry<Jet<D, ORDER, N>>,
        kind: MatrixKind,
        scales: DiatomicChannelScales,
        projectors: AcpProjectors,
        statics: Option<&'a super::static_blocks::StaticBlocks>,
    ) -> Result<Self> {
        let periodic = !geometry.is_molecular();
        kind.ensure_supported(periodic)?;
        if geometry.coefficients.len() != shells.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "Jet element builder coefficients".to_string(),
                expected: format!("{} shells", shells.len()),
                actual: format!("{} coefficient sets", geometry.coefficients.len()),
            });
        }
        if geometry.h0_exponent_scale.len() != shells.len()
            || geometry.acp_exponent_scale.len() != projectors.specs.len()
        {
            return Err(GxtbError::DimensionMismatch {
                context: "Jet element builder exponent scales".to_string(),
                expected: format!(
                    "{} shell scales and {} projector scales",
                    shells.len(),
                    projectors.specs.len()
                ),
                actual: format!(
                    "{} shell scales and {} projector scales",
                    geometry.h0_exponent_scale.len(),
                    geometry.acp_exponent_scale.len()
                ),
            });
        }
        if periodic && (geometry.lattice.is_none() || geometry.cell.is_none()) {
            return Err(GxtbError::InvalidInput(
                "Jet element builder: a periodic seeded geometry must carry BOTH the Jet lattice \
                 rows and the base f64 cell (a non-home image list without them has no \
                 translation to fold over)"
                    .to_string(),
            ));
        }
        if periodic && geometry.images.first() != Some(&[0, 0, 0]) {
            return Err(GxtbError::InvalidInput(
                "Jet element builder: the band image list must start with the home image \
                 (the production `lattice_translations_within` order)"
                    .to_string(),
            ));
        }
        if kind == MatrixKind::H0 && geometry.cn_h0.len() != geometry.positions.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "Jet element builder H0 coordination-number leg".to_string(),
                expected: format!("{} seeded CN^H0 values", geometry.positions.len()),
                actual: format!(
                    "{} (the H0 kind needs the g-xTB erf CN seeded)",
                    geometry.cn_h0.len()
                ),
            });
        }
        let layout = match kind {
            MatrixKind::AcpProjectorOverlap => {
                if projectors.rows() == 0 {
                    return Err(GxtbError::InvalidInput(
                        "Jet element builder: the ACP projector overlap needs at least one \
                         active projector (none enumerated for this geometry/options)"
                            .to_string(),
                    ));
                }
                for (index, projector) in projectors.specs.iter().enumerate() {
                    if projector.atom_index >= geometry.positions.len() {
                        return Err(GxtbError::DimensionMismatch {
                            context: format!("Jet element builder projector {index}"),
                            expected: format!("an atom index below {}", geometry.positions.len()),
                            actual: format!("atom {}", projector.atom_index),
                        });
                    }
                }
                Layout::ProjectorRows
            }
            _ => Layout::SquareAo,
        };
        let fold = match (&geometry.cell, kind) {
            (None, _) => None,
            (Some(cell), MatrixKind::AcpProjectorOverlap) => Some(PeriodicFold::acp(
                cell,
                &geometry.base_positions(),
                &projectors,
                shells,
            )?),
            (Some(cell), MatrixKind::Moment { .. }) => {
                Some(PeriodicFold::aes_moment(cell, shells)?)
            }
            (Some(cell), _) => Some(PeriodicFold::band(cell, &geometry.images, shells)),
        };
        for (index, shell) in shells.iter().enumerate() {
            if shell.atom_index >= geometry.positions.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("Jet element builder shell {index}"),
                    expected: format!("an atom index below {}", geometry.positions.len()),
                    actual: format!("atom {}", shell.atom_index),
                });
            }
            let coefficients = &geometry.coefficients[index];
            if coefficients.raw.len() != shell.exponents.len()
                || coefficients.h0.len() != shell.h0_exponents.len()
            {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("Jet element builder shell {index} coefficients"),
                    expected: format!(
                        "{} raw / {} H0 primitives",
                        shell.exponents.len(),
                        shell.h0_exponents.len()
                    ),
                    actual: format!(
                        "{} raw / {} H0",
                        coefficients.raw.len(),
                        coefficients.h0.len()
                    ),
                });
            }
        }
        let nao = shells
            .last()
            .map(|shell| shell.ao_offset + shell.ao_count)
            .unwrap_or(0);
        Ok(Self {
            shells,
            geometry,
            kind,
            scales,
            moment_origin: [0.0; 3],
            nao,
            fold,
            projectors,
            acp_in_h0_basis: kind == MatrixKind::AcpProjectorOverlap
                && crate::diagnostics::env_flag("ACP_H0BASIS"),
            layout,
            statics: if periodic { None } else { statics },
        })
    }

    /// Row and column counts of the matrix this builder produces
    /// (`nao × nao`, or `nproj × nao` for the ACP projector overlap).
    pub fn shape(&self) -> (usize, usize) {
        match self.layout {
            Layout::SquareAo => (self.nao, self.nao),
            Layout::ProjectorRows => (self.projectors.rows(), self.nao),
        }
    }

    /// The active ACP projectors (empty for every other kind).
    pub fn projectors(&self) -> &AcpProjectors {
        &self.projectors
    }

    /// `true` when the builder folds over a cell's images.
    pub fn is_periodic(&self) -> bool {
        self.fold.is_some()
    }

    /// Set the Cartesian moment origin (default: the coordinate origin).
    pub fn with_moment_origin(mut self, origin: [f64; 3]) -> Self {
        self.moment_origin = origin;
        self
    }

    /// AO dimension of the matrices this builder produces.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Which matrix kind this builder assembles.
    pub fn kind(&self) -> MatrixKind {
        self.kind
    }

    /// The seeded geometry.
    pub fn geometry(&self) -> &'a SeededGeometry<Jet<D, ORDER, N>> {
        self.geometry
    }

    /// The H0-exponent basis of shell `index` as Jets: the production
    /// `h0_exponents` times the seed's per-shell scale (a constant `1`, or the
    /// log direction of a `qvszp_exponent_scale` parameter seed).
    fn h0_exponents(&self, index: usize) -> Vec<Jet<D, ORDER, N>> {
        let scale = self.geometry.h0_exponent_scale[index];
        self.shells[index]
            .h0_exponents
            .iter()
            .map(|exponent| Jet::<D, ORDER, N>::constant(*exponent) * scale)
            .collect()
    }

    /// The Jet-valued spherical block of one pair, image-summed (design §1.5
    /// `per_pair_block`).
    ///
    /// For the AO kinds `left`/`right` are shell indices: rows index the LEFT
    /// shell's AOs, columns the RIGHT shell's, and the caller scatters the
    /// block symmetrically. For [`MatrixKind::AcpProjectorOverlap`] `left` is
    /// a projector index (rows = its `2l_p + 1` spherical components) and
    /// `right` a shell index. Every entry carries the full Taylor expansion of
    /// that matrix element in the seeded directions.
    ///
    /// On a cell the block is the production image fold of its kind (module
    /// docs): the screen is evaluated on the base `f64` geometry, the RIGHT
    /// (AO) centre is shifted by the Jet translation `T = n·A(t)`, and the
    /// images accumulate from `+0.0` in production order. A molecule takes
    /// its single home block verbatim (no `+ 0` on the centre — that would
    /// turn a `-0.0` coordinate into `+0.0` and break the `f64` bit parity).
    ///
    /// # Errors
    /// Indices out of range, or any kernel failure (a non-finite exponent, an
    /// unsupported angular momentum).
    pub fn per_pair_block(
        &self,
        left_index: usize,
        right_index: usize,
    ) -> Result<Vec<Vec<Jet<D, ORDER, N>>>> {
        let right = self.shells.get(right_index).ok_or_else(|| {
            GxtbError::InvalidInput(format!("Jet element builder: no shell {right_index}"))
        })?;
        let (left_atom, left_rows) = match self.layout {
            Layout::SquareAo => {
                let left = self.shells.get(left_index).ok_or_else(|| {
                    GxtbError::InvalidInput(format!("Jet element builder: no shell {left_index}"))
                })?;
                (left.atom_index, 2 * left.angular_momentum + 1)
            }
            Layout::ProjectorRows => {
                let projector = self.projectors.specs.get(left_index).ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "Jet element builder: no projector {left_index}"
                    ))
                })?;
                (projector.atom_index, 2 * projector.angular + 1)
            }
        };
        let center_left = self.geometry.positions[left_atom];
        let center_right_home = self.geometry.positions[right.atom_index];

        let Some(fold) = &self.fold else {
            let zero = [Jet::<D, ORDER, N>::constant(0.0); 3];
            return self.image_block(
                left_index,
                right_index,
                center_left,
                center_right_home,
                &zero,
                true,
            );
        };

        if let MatrixKind::Moment { power, gauge } = self.kind {
            // A fixed origin is refused on a cell (`ensure_supported`), so the
            // gauge here is one of the two AES ones and the fold is the AES
            // moment convention, not the band one.
            return self.aes_moment_pair_block(left_index, right_index, fold, power, gauge);
        }

        let mut out = vec![
            vec![Jet::<D, ORDER, N>::constant(0.0); 2 * right.angular_momentum + 1];
            left_rows
        ];
        let base_left = [
            center_left[0].value(),
            center_left[1].value(),
            center_left[2].value(),
        ];
        for image in &fold.images {
            let t = image.translation;
            if !self.image_included(left_index, right, base_left, image, fold.cutoff) {
                continue;
            }
            let translation = self.geometry.translation(image.n)?;
            let center_right = [
                center_right_home[0] + translation[0],
                center_right_home[1] + translation[1],
                center_right_home[2] + translation[2],
            ];
            debug_assert!(
                center_right
                    .iter()
                    .zip(t.iter())
                    .zip(center_right_home.iter())
                    .all(|((jet, &t), home)| jet.value().to_bits() == (home.value() + t).to_bits()),
                "image centre must be the production `right.center + t`"
            );
            let block = self.image_block(
                left_index,
                right_index,
                center_left,
                center_right,
                &translation,
                image.is_home(),
            )?;
            for (out_row, row) in out.iter_mut().zip(block.iter()) {
                for (slot, value) in out_row.iter_mut().zip(row.iter()) {
                    *slot += *value;
                }
            }
        }
        Ok(out)
    }

    /// The AES per-pair gauged moment fold of ONE shell pair on a cell (stage
    /// The periodic Jet seed): `integrals::aes_build::build_aes_moment_block_cache_periodic`,
    /// rule for rule, with every centre and every gauge origin a Jet.
    ///
    /// Both gauges are folded whatever `gauge` asks for, because a SAME-ATOM
    /// pair's answer is their half-sum under either request — which is what
    /// production stores for such a pair (`right_gauge: None`) and what its
    /// weight-1.0 consumers read for both attributions. The two gauges are
    /// also what the retiring the periodic finite-difference rows consumer wants at once, so nothing is wasted.
    ///
    /// The image sums accumulate from `+0.0` in image order where production
    /// seeds them from the first surviving image's block; at `T = f64` that is
    /// bit-neutral for every finite entry (`0.0 + x == x`) except that an
    /// entry whose first contribution is `-0.0` comes out `+0.0`.
    fn aes_moment_pair_block(
        &self,
        left_index: usize,
        right_index: usize,
        fold: &PeriodicFold,
        power: [usize; 3],
        gauge: MomentGauge,
    ) -> Result<Vec<Vec<Jet<D, ORDER, N>>>> {
        let (mut left, mut right) =
            self.aes_moment_pair_fold(left_index, right_index, fold, &[power])?;
        Ok(match gauge {
            MomentGauge::AesPairRight => right.pop().unwrap_or_default(),
            // `Origin` was refused by the fold; `AesPairLeft` is the remaining one.
            _ => left.pop().unwrap_or_default(),
        })
    }

    /// The AES per-pair gauged moment fold of ONE shell pair for SEVERAL
    /// Cartesian powers in one image walk (the periodic frozen-kernel Jet: the frozen-kernel Jet reads
    /// all nine AES powers of every pair) — `(left-gauge blocks, right-gauge
    /// blocks)`, one per power in the order given, with the fold rules of
    /// `Self::aes_moment_pair_block` (a SAME-ATOM pair returns the half-sum
    /// under BOTH gauges). Each power's image sum is the single-power fold's,
    /// entry for entry and in the same order; only the per-image contracted
    /// functions of the right shell are built once instead of once per power.
    ///
    /// # Errors
    /// A builder that is not an AES moment kind on a cell; indices out of
    /// range; any kernel failure.
    pub fn aes_moment_pair_blocks(
        &self,
        left_index: usize,
        right_index: usize,
        powers: &[[usize; 3]],
    ) -> Result<AesGaugeBlocks<Jet<D, ORDER, N>>> {
        let (Some(fold), MatrixKind::Moment { .. }) = (&self.fold, self.kind) else {
            return Err(GxtbError::InvalidInput(format!(
                "Jet element builder: the multi-power AES moment fold needs a periodic AES \
                 moment builder, not {}",
                self.kind.label()
            )));
        };
        if left_index >= self.shells.len() || right_index >= self.shells.len() {
            return Err(GxtbError::InvalidInput(format!(
                "Jet element builder: no shell pair ({left_index}, {right_index})"
            )));
        }
        self.aes_moment_pair_fold(left_index, right_index, fold, powers)
    }

    /// The fold body shared by `Self::aes_moment_pair_block` and
    /// [`Self::aes_moment_pair_blocks`].
    fn aes_moment_pair_fold(
        &self,
        left_index: usize,
        right_index: usize,
        fold: &PeriodicFold,
        powers: &[[usize; 3]],
    ) -> Result<AesGaugeBlocks<Jet<D, ORDER, N>>> {
        // `MomentGauge::Origin` on a cell is the typed refusal of
        // `ensure_supported`; re-asserted here so this body can never be the
        // one that invents a periodic fixed-origin moment.
        self.kind.ensure_supported(true)?;
        let left = &self.shells[left_index];
        let right = &self.shells[right_index];
        let (la, lb) = (left.angular_momentum, right.angular_momentum);
        let same_atom = left.atom_index == right.atom_index;
        let center_left = self.geometry.positions[left.atom_index];
        let center_right_home = self.geometry.positions[right.atom_index];
        let left_exponents = constant_exponents(&left.exponents);
        let right_exponents = constant_exponents(&right.exponents);
        let left_shell = ShellFunctions {
            angular_momentum: la,
            center: center_left,
            exponents: &left_exponents,
            coefficients: &self.geometry.coefficients[left_index].raw,
        };

        // One image's LEFT- and RIGHT-gauge spherical blocks per power: the
        // right shell (centre AND right gauge) shifted to `r_right + T`, the
        // left gauge kept home — `image_blocks` of the production cache.
        let image_blocks = |n: [i32; 3]| -> Result<AesGaugeBlocks<Jet<D, ORDER, N>>> {
            let translation = self.geometry.translation(n)?;
            let center_right = [
                center_right_home[0] + translation[0],
                center_right_home[1] + translation[1],
                center_right_home[2] + translation[2],
            ];
            let right_shell = ShellFunctions {
                angular_momentum: lb,
                center: center_right,
                exponents: &right_exponents,
                coefficients: &self.geometry.coefficients[right_index].raw,
            };
            let mut lefts = Vec::with_capacity(powers.len());
            let mut rights = Vec::with_capacity(powers.len());
            // Every power of one gauge from the shell-pair kernel: each block
            // is bit-identical to its per-function, single-power build.
            let carts_left = moment_blocks_shells(&left_shell, &right_shell, center_left, powers)?;
            let carts_right =
                moment_blocks_shells(&left_shell, &right_shell, center_right, powers)?;
            for (cart_left, cart_right) in carts_left.iter().zip(carts_right.iter()) {
                lefts.push(spherical_block(cart_left, la, lb)?);
                rights.push(spherical_block(cart_right, la, lb)?);
            }
            Ok((lefts, rights))
        };

        let zero_block = vec![vec![Jet::<D, ORDER, N>::constant(0.0); 2 * lb + 1]; 2 * la + 1];
        let mut left_sum = vec![zero_block.clone(); powers.len()];
        let mut right_sum = vec![zero_block; powers.len()];
        let mut contributed = false;
        // The production "nearest image" fallback: a pair whose minimum-image
        // separation exceeds the cutoff (possible when the cell half-diagonal
        // is larger than it) still gets a valid — negligible — block instead
        // of an error, built on the single nearest image.
        let mut nearest_image = [0i32; 3];
        let mut nearest_separation = f64::INFINITY;
        for image in &fold.images {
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
                nearest_image = image.n;
            }
            if separation > fold.cutoff
                || crate::integrals::shell_pair_overlap_negligible(
                    left,
                    right,
                    separation * separation,
                    crate::integrals::AES_SCREEN_LN_TOL,
                )
            {
                continue;
            }
            let (image_left, image_right) = image_blocks(image.n)?;
            for (sum, block) in left_sum.iter_mut().zip(image_left.iter()) {
                for (out_row, row) in sum.iter_mut().zip(block.iter()) {
                    for (slot, value) in out_row.iter_mut().zip(row.iter()) {
                        *slot += *value;
                    }
                }
            }
            for (sum, block) in right_sum.iter_mut().zip(image_right.iter()) {
                for (out_row, row) in sum.iter_mut().zip(block.iter()) {
                    for (slot, value) in out_row.iter_mut().zip(row.iter()) {
                        *slot += *value;
                    }
                }
            }
            contributed = true;
        }
        if !contributed {
            let (image_left, image_right) = image_blocks(nearest_image)?;
            left_sum = image_left;
            right_sum = image_right;
        }
        if same_atom {
            // `½(left + right)`, in the production operation order
            // (`left.add_assign(right)` then `scaled(0.5)`), under BOTH gauges.
            for (sum, other) in left_sum.iter_mut().zip(right_sum.iter()) {
                for (out_row, row) in sum.iter_mut().zip(other.iter()) {
                    for (slot, value) in out_row.iter_mut().zip(row.iter()) {
                        *slot = (*slot + *value) * 0.5;
                    }
                }
            }
            right_sum = left_sum.clone();
        }
        Ok((left_sum, right_sum))
    }

    /// The production image screen of this kind, on the base `f64` geometry.
    fn image_included(
        &self,
        left_index: usize,
        right: &ShellBasis,
        base_left: [f64; 3],
        image: &LatticeImage,
        cutoff: f64,
    ) -> bool {
        let t = image.translation;
        match self.layout {
            // `integrals::band_pair_image_included` on
            // `δ = left.center − right.center − T` (that operation order).
            Layout::SquareAo => {
                let left = &self.shells[left_index];
                let delta = [
                    left.center[0] - right.center[0] - t[0],
                    left.center[1] - right.center[1] - t[1],
                    left.center[2] - right.center[2] - t[2],
                ];
                let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                let distance = distance2.sqrt();
                band_pair_image_included(left, right, image.is_home(), distance, distance2, cutoff)
            }
            // `build_acp_projector_overlap`: home always kept, a non-home
            // image kept iff the projector-centre-to-shifted-AO-centre
            // distance is within the cutoff (no overlap screen, same-atom
            // pairs and self-images kept).
            Layout::ProjectorRows => {
                if image.is_home() {
                    return true;
                }
                let shifted = [
                    right.center[0] + t[0],
                    right.center[1] + t[1],
                    right.center[2] + t[2],
                ];
                let d = [
                    base_left[0] - shifted[0],
                    base_left[1] - shifted[1],
                    base_left[2] - shifted[2],
                ];
                let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                distance <= cutoff
            }
        }
    }

    /// One image's contribution to a pair block. `translation` is the Jet
    /// `T` of this image (the exact zero vector for a molecule's home image);
    /// `center_right` is already `r_right + T`.
    fn image_block(
        &self,
        left_index: usize,
        right_index: usize,
        center_left: [Jet<D, ORDER, N>; 3],
        center_right: [Jet<D, ORDER, N>; 3],
        translation: &[Jet<D, ORDER, N>; 3],
        home: bool,
    ) -> Result<Vec<Vec<Jet<D, ORDER, N>>>> {
        let right = &self.shells[right_index];
        let lb = right.angular_momentum;
        let cr = &self.geometry.coefficients[right_index];
        // A molecule's pair whose two centres no direction moves: the stored
        // unit-coefficient blocks contracted with the coefficient Jets.
        let statics = self.statics.filter(|_| {
            home && super::static_blocks::is_static_center(&center_left)
                && super::static_blocks::is_static_center(&center_right)
        });
        if self.layout == Layout::ProjectorRows {
            if !self.acp_in_h0_basis
                && let Some(block) = statics.and_then(|statics| {
                    statics
                        .projector(left_index, right_index)
                        .block(&cr.raw, self.geometry.acp_exponent_scale[left_index])
                })
            {
                return Ok(block);
            }
            let projector = &self.projectors.specs[left_index];
            let projector_exponent = Jet::<D, ORDER, N>::constant(projector.exponent)
                * self.geometry.acp_exponent_scale[left_index];
            let (exponents, coefficients) = if self.acp_in_h0_basis {
                (self.h0_exponents(right_index), &cr.h0)
            } else {
                (constant_exponents(&right.exponents), &cr.raw)
            };
            return acp_projector_block(
                projector.angular,
                projector_exponent,
                center_left,
                lb,
                center_right,
                &exponents,
                coefficients,
            );
        }
        let left = &self.shells[left_index];
        let la = left.angular_momentum;
        let cl = &self.geometry.coefficients[left_index];
        let static_pair = statics
            .filter(|_| left_index <= right_index)
            .map(|statics| statics.pair(left_index, right_index));
        match self.kind {
            MatrixKind::RawOverlap => {
                if let Some(block) = static_pair.and_then(|pair| pair.raw_overlap(&cl.raw, &cr.raw))
                {
                    return Ok(block);
                }
                // The shell-pair kernel: bit-identical to the per-function
                // `cartesian_overlap_block_jet` of the contracted functions.
                let cart = overlap_block_shells(
                    &ShellFunctions {
                        angular_momentum: la,
                        center: center_left,
                        exponents: &constant_exponents(&left.exponents),
                        coefficients: &cl.raw,
                    },
                    &ShellFunctions {
                        angular_momentum: lb,
                        center: center_right,
                        exponents: &constant_exponents(&right.exponents),
                        coefficients: &cr.raw,
                    },
                )?;
                spherical_block(&cart, la, lb)
            }
            MatrixKind::Moment { power, gauge } => {
                let lf = contracted_functions_jet(
                    la,
                    center_left,
                    &constant_exponents(&left.exponents),
                    &cl.raw,
                );
                let rf = contracted_functions_jet(
                    lb,
                    center_right,
                    &constant_exponents(&right.exponents),
                    &cr.raw,
                );
                // A MOLECULE has one image, so the gauge is just which centre
                // the origin sits on (`build_aes_moment_block_cache`'s
                // molecular path: `left.center` / `right.center`, and the two
                // coincide for a same-atom pair, where production keeps only
                // the left one).
                let origin = match gauge {
                    MomentGauge::Origin => self.moment_origin.map(Jet::<D, ORDER, N>::constant),
                    MomentGauge::AesPairLeft => center_left,
                    MomentGauge::AesPairRight => center_right,
                };
                let cart = cartesian_moment_block_jet(&lf, &rf, origin, power)?;
                spherical_block(&cart, la, lb)
            }
            MatrixKind::ScaledOverlap => {
                self.scaled_image_block(left_index, right_index, center_left, center_right, home)
            }
            MatrixKind::H0 => {
                let scaled = self.scaled_image_block(
                    left_index,
                    right_index,
                    center_left,
                    center_right,
                    home,
                )?;
                let a = left.h0_shell;
                let b = right.h0_shell;
                let same_atom = left.atom_index == right.atom_index;
                // The band builder's per-image distance `|δ|`,
                // `δ = (r_l − r_r) − T` in that operation order. A same-atom
                // HOME pair has `δ ≡ 0` — a constant, not a Jet `sqrt(0)`.
                let distance = if home && same_atom {
                    Jet::<D, ORDER, N>::constant(0.0)
                } else {
                    let home_right = self.geometry.positions[right.atom_index];
                    let delta = [
                        center_left[0] - home_right[0] - translation[0],
                        center_left[1] - home_right[1] - translation[1],
                        center_left[2] - home_right[2] - translation[2],
                    ];
                    seed::norm(&delta)
                };
                let level_a = self.shell_level(left_index);
                let level_b = self.shell_level(right_index);
                let mut prefactor = h0_image_prefactor(a, b, level_a, level_b, distance);
                // The global `h0_kshell` direction (absent unless seeded): the
                // prefactor is LINEAR in `W_ab`, so the seeded pair factor is
                // the base one times the weighted mean of the two shell seeds.
                if let Some(seeds) = self.geometry.parameters.shell_kshell_scale.as_ref() {
                    let (weight_a, weight_b) = kshell_pair_weights(a, b);
                    prefactor *= seeds[left_index] * weight_a + seeds[right_index] * weight_b;
                }
                let home_same_shell = home && left_index == right_index;
                let mut out = scaled;
                for (row, out_row) in out.iter_mut().enumerate() {
                    for (col, slot) in out_row.iter_mut().enumerate() {
                        if home_same_shell && row == col {
                            // The band builder's diagonal rule: the CN-shifted
                            // shell level, not `f·S̃`.
                            *slot = level_a;
                        } else {
                            *slot = prefactor * *slot;
                        }
                    }
                }
                Ok(out)
            }
            MatrixKind::AcpProjectorOverlap | MatrixKind::AesInteraction => self
                .kind
                .ensure_supported(self.fold.is_some())
                .map(|()| Vec::new()),
        }
    }

    /// The projector-form scaled block `S̃(T)` of one image (the
    /// [`MatrixKind::ScaledOverlap`] body, shared with the H0 kind).
    fn scaled_image_block(
        &self,
        left_index: usize,
        right_index: usize,
        center_left: [Jet<D, ORDER, N>; 3],
        center_right: [Jet<D, ORDER, N>; 3],
        home: bool,
    ) -> Result<Vec<Vec<Jet<D, ORDER, N>>>> {
        let left = &self.shells[left_index];
        let right = &self.shells[right_index];
        let (la, lb) = (left.angular_momentum, right.angular_momentum);
        let (cl, cr) = (
            &self.geometry.coefficients[left_index],
            &self.geometry.coefficients[right_index],
        );
        // A molecule's fixed-centre pair: the stored H0-basis blocks (already
        // placed as below) in the two seeded exponent scales.
        if home
            && left_index <= right_index
            && super::static_blocks::is_static_center(&center_left)
            && super::static_blocks::is_static_center(&center_right)
            && let Some(block) = self.statics.and_then(|statics| {
                statics.pair(left_index, right_index).scaled(
                    &cl.h0,
                    &cr.h0,
                    self.geometry.h0_exponent_scale[left_index],
                    self.geometry.h0_exponent_scale[right_index],
                )
            })
        {
            return Ok(block);
        }
        // The shell-pair kernel: bit-identical to the per-function
        // `cartesian_overlap_block_jet` of the H0-basis contracted functions.
        let cart = overlap_block_shells(
            &ShellFunctions {
                angular_momentum: la,
                center: center_left,
                exponents: &self.h0_exponents(left_index),
                coefficients: &cl.h0,
            },
            &ShellFunctions {
                angular_momentum: lb,
                center: center_right,
                exponents: &self.h0_exponents(right_index),
                coefficients: &cr.h0,
            },
        )?;
        let sph = spherical_block(&cart, la, lb)?;
        // Onsite = same atom AND coincident centers, decided on the BASE
        // `f64` geometry exactly as `scaled_spherical_block_from_functions`
        // decides it (a periodic IMAGE of the same atom keeps its atom index
        // but sits at a shifted centre and takes the scaled branch). That is
        // a constant branch (the shell list is fixed), so it carries no
        // derivative information and needs no kink margin.
        if home && left.atom_index == right.atom_index && coincident(left, right) {
            return Ok(sph);
        }
        let scales = pair_diatomic_scales(left, right, self.scales);
        if scales.is_unit() {
            return Ok(sph);
        }
        let bond = [
            center_left[0] - center_right[0],
            center_left[1] - center_right[1],
            center_left[2] - center_right[2],
        ];
        Ok(scaled_block_value_projector_form(
            &sph, la, lb, bond, scales,
        ))
    }

    /// The CN-shifted H0 shell level as a Jet: `ε_l(CN) = ε_l⁰ +
    /// (∂ε_l/∂CN)·(CN(t) − CN⁰)` — exact, the level is linear in the CN
    /// (`h0_shell_level`), and the base value is the stored `h0_shell.level`
    /// bit for bit (`x + (±0.0) == x`).
    fn shell_level(&self, shell_index: usize) -> Jet<D, ORDER, N> {
        let shell = &self.shells[shell_index];
        let cn = self.geometry.cn_h0[shell.atom_index];
        let shift = cn - cn.value();
        let mut level = Jet::<D, ORDER, N>::constant(shell.h0_shell.level)
            + shift * shell.shell_level_derivative_factor;
        // The two mechanism-A parameter directions of the level (stage
        // The analytic force-loss adjoint), each ADDITIVE in its own parameter:
        //   ε = selfenergy − cn_shift·CN
        // so `∂ε/∂selfenergy = 1` and `∂ε/∂cn_shift = −CN` — the SECOND uses
        // the FULL seeded `CN(t)`, not the `CN(t) − CN⁰` increment, because
        // the slope multiplies the whole coordination number. Absent a seed
        // the expression above is returned unchanged.
        if let Some(seeds) = self.geometry.parameters.shell_level_shift.as_ref() {
            level += seeds[shell_index];
        }
        if let Some(seeds) = self.geometry.parameters.shell_level_cn_shift.as_ref() {
            level -= seeds[shell_index] * cn;
        }
        level
    }

    /// The pairs, in the production order: shells `left <= right`, or every
    /// `(projector, shell)` for the ACP kind.
    fn pairs(&self) -> Vec<(usize, usize)> {
        match self.layout {
            Layout::SquareAo => (0..self.shells.len())
                .flat_map(|left| (left..self.shells.len()).map(move |right| (left, right)))
                .collect(),
            Layout::ProjectorRows => (0..self.projectors.specs.len())
                .flat_map(|p| (0..self.shells.len()).map(move |s| (p, s)))
                .collect(),
        }
    }

    /// `(row offset, column offset, mirror?)` of a pair's block in the
    /// assembled matrix.
    fn placement(&self, left_index: usize, right_index: usize) -> (usize, usize, bool) {
        let right = &self.shells[right_index];
        match self.layout {
            Layout::SquareAo => {
                let left = &self.shells[left_index];
                (
                    left.ao_offset,
                    right.ao_offset,
                    left.ao_offset != right.ao_offset,
                )
            }
            Layout::ProjectorRows => (
                self.projectors.specs[left_index].row_offset,
                right.ao_offset,
                false,
            ),
        }
    }
}

/// The production coincidence test of `scaled_spherical_block_from_functions`,
/// on the base `f64` centers.
fn coincident(left: &ShellBasis, right: &ShellBasis) -> bool {
    let dx = left.center[0] - right.center[0];
    let dy = left.center[1] - right.center[1];
    let dz = left.center[2] - right.center[2];
    dx * dx + dy * dy + dz * dz < 1.0e-20
}

// ---------------------------------------------------------------------------
// Masks and results
// ---------------------------------------------------------------------------

/// Which multi-indices an exit is asked for.
#[derive(Clone, Debug, PartialEq)]
enum MaskRequest<const D: usize> {
    /// Every `α` with `|α| ≤ degree`, in the Jet's graded-lex order.
    UpToDegree(usize),
    /// Exactly these, in the order given.
    Exactly(Vec<[u8; D]>),
}

/// The multi-index selection handed to [`materialize`] / [`contract`], with
/// the design §1.5 memory escape hatch.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterializeMask<const D: usize> {
    request: MaskRequest<D>,
    allow_full: bool,
}

impl<const D: usize> MaterializeMask<D> {
    /// Every multi-index of total degree `degree` or less.
    ///
    /// # Errors
    /// `degree > 4` (outside the [`Jet`] truncation range).
    pub fn up_to_degree(degree: usize) -> Result<Self> {
        if degree > 4 {
            return Err(GxtbError::InvalidInput(format!(
                "Jet materialize mask: degree must be in 0..=4, got {degree}"
            )));
        }
        Ok(Self {
            request: MaskRequest::UpToDegree(degree),
            allow_full: false,
        })
    }

    /// Exactly the listed multi-indices.
    ///
    /// # Errors
    /// An empty list.
    pub fn exactly(alphas: Vec<[u8; D]>) -> Result<Self> {
        if alphas.is_empty() {
            return Err(GxtbError::InvalidInput(
                "Jet materialize mask: no multi-index requested".to_string(),
            ));
        }
        Ok(Self {
            request: MaskRequest::Exactly(alphas),
            allow_full: false,
        })
    }

    /// Lift the design §1.5 `|α| ≤ 2` materialization limit for this mask.
    ///
    /// The limit exists because a full fourth-order set is ~140 MB per matrix
    /// kind at `nao = 500`; a caller that has done that arithmetic and wants
    /// the matrices anyway says so here, and the refusal message quotes the
    /// byte count so the decision is informed.
    pub fn allow_full(mut self) -> Self {
        self.allow_full = true;
        self
    }

    /// Whether the `|α| ≤ 2` limit was lifted.
    pub fn is_full_allowed(&self) -> bool {
        self.allow_full
    }

    /// Resolve the request against a concrete Jet instantiation.
    fn resolve<const ORDER: usize, const NC: usize>(&self) -> Result<Vec<[u8; D]>> {
        match &self.request {
            MaskRequest::UpToDegree(degree) => {
                if *degree > ORDER {
                    return Err(GxtbError::InvalidInput(format!(
                        "Jet materialize mask asks for degree {degree} from a Jet truncated at \
                         order {ORDER}"
                    )));
                }
                Ok(Jet::<D, ORDER, NC>::MULTI_INDEX
                    .iter()
                    .filter(|alpha| degree_of(alpha) <= *degree)
                    .copied()
                    .collect())
            }
            MaskRequest::Exactly(alphas) => {
                for alpha in alphas {
                    if degree_of(alpha) > ORDER {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet materialize mask asks for {alpha:?} (degree {}) from a Jet \
                             truncated at order {ORDER}",
                            degree_of(alpha)
                        )));
                    }
                }
                Ok(alphas.clone())
            }
        }
    }
}

/// `|α| = Σ_d α_d`.
fn degree_of<const D: usize>(alpha: &[u8; D]) -> usize {
    alpha.iter().map(|a| usize::from(*a)).sum()
}

/// The materialized derivative matrices of one matrix kind (design §1.5
/// `JetMatrixSet{multi_index, matrices}`).
///
/// Every matrix is `∂^α X` — [`Normalization::Derivative`], never the Taylor
/// coefficient. There is no accessor that returns `c_α`.
#[derive(Clone, Debug)]
pub struct JetMatrixSet<const D: usize> {
    multi_index: Vec<[u8; D]>,
    matrices: Vec<Matrix>,
    kind: MatrixKind,
}

impl<const D: usize> JetMatrixSet<D> {
    /// The normalization of every matrix in the set: always
    /// [`Normalization::Derivative`].
    pub fn normalization(&self) -> Normalization {
        Normalization::Derivative
    }

    /// Which matrix kind these are derivatives of.
    pub fn kind(&self) -> MatrixKind {
        self.kind
    }

    /// The multi-indices, in the order the matrices are stored.
    pub fn multi_index(&self) -> &[[u8; D]] {
        &self.multi_index
    }

    /// The matrices, in multi-index order.
    pub fn matrices(&self) -> &[Matrix] {
        &self.matrices
    }

    /// `∂^α X`, or `None` when `α` was not materialized.
    pub fn derivative(&self, alpha: &[u8; D]) -> Option<&Matrix> {
        self.multi_index
            .iter()
            .position(|listed| listed == alpha)
            .map(|index| &self.matrices[index])
    }

    /// Move a materialized derivative out of the set.
    pub(crate) fn into_derivative(mut self, alpha: &[u8; D]) -> Option<Matrix> {
        self.multi_index
            .iter()
            .position(|listed| listed == alpha)
            .map(|index| self.matrices.swap_remove(index))
    }

    /// One element of `∂^α X` as a normalization-tagged [`Coefficient`].
    pub fn element(&self, alpha: &[u8; D], mu: usize, nu: usize) -> Option<Coefficient<D>> {
        let matrix = self.derivative(alpha)?;
        if mu >= matrix.nrows() || nu >= matrix.ncols() {
            return None;
        }
        Some(Coefficient::derivative_of(*alpha, matrix[(mu, nu)]))
    }

    /// Number of materialized multi-indices.
    pub fn len(&self) -> usize {
        self.multi_index.len()
    }

    /// `true` when nothing was materialized.
    pub fn is_empty(&self) -> bool {
        self.multi_index.is_empty()
    }
}

/// Streamed traces `Σ_μν W_μν ∂^α X_μν`, one row per supplied weight
/// (design §1.5 `contract`).
#[derive(Clone, Debug)]
pub struct JetTraceSet<const D: usize> {
    multi_index: Vec<[u8; D]>,
    /// `traces[weight][alpha]`.
    traces: Vec<Vec<f64>>,
    kind: MatrixKind,
}

impl<const D: usize> JetTraceSet<D> {
    /// Always [`Normalization::Derivative`]: the traces are of `∂^α X`.
    pub fn normalization(&self) -> Normalization {
        Normalization::Derivative
    }

    /// Which matrix kind was contracted.
    pub fn kind(&self) -> MatrixKind {
        self.kind
    }

    /// The multi-indices, in trace-column order.
    pub fn multi_index(&self) -> &[[u8; D]] {
        &self.multi_index
    }

    /// Number of weights contracted against.
    pub fn weights(&self) -> usize {
        self.traces.len()
    }

    /// `Σ_μν W_μν ∂^α X_μν` for weight `weight`, or `None` when the weight or
    /// the multi-index was not part of the contraction.
    pub fn trace(&self, weight: usize, alpha: &[u8; D]) -> Option<f64> {
        let row = self.traces.get(weight)?;
        let index = self.multi_index.iter().position(|listed| listed == alpha)?;
        Some(row[index])
    }

    /// The whole trace row of one weight, in multi-index order.
    pub fn row(&self, weight: usize) -> Option<&[f64]> {
        self.traces.get(weight).map(Vec::as_slice)
    }
}

// ---------------------------------------------------------------------------
// The two exits
// ---------------------------------------------------------------------------

/// Reject a multi-index whose degree exceeds what the seeds are exact to.
fn check_driver_order<const D: usize>(alphas: &[[u8; D]], driver_order: usize) -> Result<()> {
    let worst = alphas.iter().map(degree_of).max().unwrap_or(0);
    if worst > driver_order {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "a degree-{worst} Jet matrix derivative from a geometry whose descriptor legs \
                 (CN, q_EEQ, contraction coefficients) are seeded exactly only to order \
                 {driver_order}"
            ),
            stage: "parameter-direction frozen-Fock derivatives (design §1.4(b)/(c): the order-3/4 descriptor drivers)".to_string(),
        });
    }
    Ok(())
}

/// Materialize `∂^α X` as `f64` matrices for every `α` the mask selects
/// (design §1.5 `materialize(builder, mask)`).
///
/// # Errors
/// * A requested `|α| > 2` without [`MaterializeMask::allow_full`] — the design notes
///   §1.5 memory rule, reported with the byte count it would have cost.
/// * A requested `|α|` above [`SeededGeometry::driver_order`].
/// * Any per-pair kernel failure.
pub fn materialize<const D: usize, const ORDER: usize, const N: usize>(
    builder: &JetElementBuilder<'_, D, ORDER, N>,
    mask: &MaterializeMask<D>,
) -> Result<JetMatrixSet<D>> {
    let alphas = mask.resolve::<ORDER, N>()?;
    let worst = alphas.iter().map(degree_of).max().unwrap_or(0);
    if worst > MATERIALIZE_DEGREE_LIMIT && !mask.is_full_allowed() {
        let nao = builder.nao();
        let bytes = alphas.len() * nao * nao * std::mem::size_of::<f64>();
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "materializing {} Jet matrices up to degree {worst} for {} at nao = {nao} \
                 ({:.1} MB); design §1.5 materializes |alpha| <= {MATERIALIZE_DEGREE_LIMIT} only \
                 and streams the rest through `contract` — pass \
                 MaterializeMask::allow_full to override",
                alphas.len(),
                builder.kind().label(),
                bytes as f64 / (1024.0 * 1024.0)
            ),
            stage: "the Jet matrix builder (design §1.5 memory budget)".to_string(),
        });
    }
    check_driver_order(&alphas, builder.geometry().driver_order)?;

    let (nrows, ncols) = builder.shape();
    let mut matrices = vec![Matrix::zeros(nrows, ncols); alphas.len()];
    let pairs = builder.pairs();
    for chunk in pairs.chunks(64) {
        let blocks = chunk
            .par_iter()
            .map(|&(left, right)| {
                builder
                    .per_pair_block(left, right)
                    .map(|block| (left, right, block))
            })
            .collect::<Result<Vec<_>>>()?;
        for (left_index, right_index, block) in blocks {
            let (row_offset, col_offset, mirror) = builder.placement(left_index, right_index);
            for (matrix, alpha) in matrices.iter_mut().zip(alphas.iter()) {
                for (i, row) in block.iter().enumerate() {
                    for (j, jet) in row.iter().enumerate() {
                        let value = jet.derivative(alpha).ok_or_else(|| {
                            GxtbError::InvalidInput(format!(
                                "Jet matrix builder: multi-index {alpha:?} is outside the \
                                 truncation of this Jet"
                            ))
                        })?;
                        let mu = row_offset + i;
                        let nu = col_offset + j;
                        matrix[(mu, nu)] = value;
                        if mirror {
                            matrix[(nu, mu)] = value;
                        }
                    }
                }
            }
        }
    }
    Ok(JetMatrixSet {
        multi_index: alphas,
        matrices,
        kind: builder.kind(),
    })
}

/// Stream the pair blocks and accumulate `Σ_μν W_μν ∂^α X_μν` for every
/// requested `α` and every supplied weight (design §1.5
/// `contract(builder, weights)`).
///
/// This is the exit the 2n+1 frozen terms want: `|α| ∈ {3, 4}` against `P`,
/// `W`, `P^{(β)}`, `W^{(β)}` is exactly such a trace, and no matrix of that
/// order is ever formed — the peak allocation is one shell-pair block.
///
/// # Errors
/// A weight of the wrong shape; a requested `|α|` above
/// [`SeededGeometry::driver_order`]; any per-pair kernel failure.
pub fn contract<const D: usize, const ORDER: usize, const N: usize>(
    builder: &JetElementBuilder<'_, D, ORDER, N>,
    weights: &[&Matrix],
    mask: &MaterializeMask<D>,
) -> Result<JetTraceSet<D>> {
    let alphas = mask.resolve::<ORDER, N>()?;
    check_driver_order(&alphas, builder.geometry().driver_order)?;
    if weights.is_empty() {
        return Err(GxtbError::InvalidInput(
            "Jet matrix contraction: no weight matrix supplied".to_string(),
        ));
    }
    let (nrows, ncols) = builder.shape();
    for (index, weight) in weights.iter().enumerate() {
        if weight.nrows() != nrows || weight.ncols() != ncols {
            return Err(GxtbError::DimensionMismatch {
                context: format!("Jet matrix contraction weight {index}"),
                expected: format!("{nrows}x{ncols}"),
                actual: format!("{}x{}", weight.nrows(), weight.ncols()),
            });
        }
    }

    let mut traces = vec![vec![0.0; alphas.len()]; weights.len()];
    let pairs = builder.pairs();
    for chunk in pairs.chunks(64) {
        // Per-pair partial traces, merged IN PAIR ORDER so the accumulation
        // is deterministic regardless of the thread schedule.
        let partials = chunk
            .par_iter()
            .map(|&(left_index, right_index)| {
                let block = builder.per_pair_block(left_index, right_index)?;
                let (row_offset, col_offset, mirror) = builder.placement(left_index, right_index);
                let mut partial = vec![vec![0.0; alphas.len()]; weights.len()];
                for (i, row) in block.iter().enumerate() {
                    for (j, jet) in row.iter().enumerate() {
                        let mu = row_offset + i;
                        let nu = col_offset + j;
                        // The pair block is scattered into (mu, nu) AND
                        // (nu, mu) unless the shells coincide (never for the
                        // rectangular projector layout), so the trace picks
                        // up both weight entries.
                        for (w, weight) in weights.iter().enumerate() {
                            let coefficient = if mirror {
                                weight[(mu, nu)] + weight[(nu, mu)]
                            } else {
                                weight[(mu, nu)]
                            };
                            // Skipping a zero WEIGHT is not the design §1.2
                            // value-sparsity trap: `coefficient` is an `f64`
                            // input, never a `T`, so nothing of the Jet is
                            // dropped. It is bit-neutral too — the omitted
                            // term is `0.0 * finite = ±0.0` and
                            // `x + (±0.0) == x` on a `+0.0`-initialized
                            // accumulator.
                            if coefficient == 0.0 {
                                continue;
                            }
                            for (a, alpha) in alphas.iter().enumerate() {
                                let value = jet.derivative(alpha).ok_or_else(|| {
                                    GxtbError::InvalidInput(format!(
                                        "Jet matrix builder: multi-index {alpha:?} is outside \
                                         the truncation of this Jet"
                                    ))
                                })?;
                                partial[w][a] += coefficient * value;
                            }
                        }
                    }
                }
                Ok(partial)
            })
            .collect::<Result<Vec<_>>>()?;
        for partial in partials {
            for (row, part) in traces.iter_mut().zip(partial.iter()) {
                for (slot, value) in row.iter_mut().zip(part.iter()) {
                    *slot += *value;
                }
            }
        }
    }
    Ok(JetTraceSet {
        multi_index: alphas,
        traces,
        kind: builder.kind(),
    })
}

// ---------------------------------------------------------------------------
// Cartesian seeding from the production drivers
// ---------------------------------------------------------------------------

/// A base geometry with the production q-vSZP shells and the geometry drivers
/// (`dq/dR`, `d²q/dR²`, `dCN/dR`, `d²CN/dR²`) needed to seed a
/// [`SeededGeometry`] whose DESCRIPTOR legs are exact to second order.
///
/// It wraps the same `RawOverlapHessianContext` the production overlap Hessian
/// is built from, so the builder and the reference contraction see one set of
/// shells and one set of drivers — a gate between them compares two derivative
/// ROUTES, not two parameterizations.
pub struct CartesianOverlapSeed {
    context: RawOverlapHessianContext,
    /// The parameter store, the molecule and the installed NN shift table:
    /// what the descriptor tables of a parameter direction are built from
    /// (the parameter-direction Jet seed step 3), and what makes the seed's base descriptors the
    /// SHIFTED ones the production build uses.
    parameters: ParameterStore,
    molecule: Molecule,
    nn_shifts: Option<std::sync::Arc<crate::nn::NnParameterShifts>>,
    /// The option-selected forms the Route-A seed recomputes from
    /// (design §1.4(b)).
    route_a: RouteAInputs,
    positions: Vec<[f64; 3]>,
    /// The base cell and the band-fold image triples (production order);
    /// `None` / `[[0,0,0]]` for a molecule.
    cell: Option<Lattice>,
    images: Vec<[i32; 3]>,
    q: Vec<f64>,
    cn: Vec<f64>,
    /// The global g-xTB erf CN (the H0 shell-level driver) with its
    /// periodic-aware first (`[nat][3N]`) and second (`[nat][3N][3N]`)
    /// derivative tables.
    cn_h0: Vec<f64>,
    dcn_h0: Vec<Vec<f64>>,
    d2cn_h0: Vec<Vec<Vec<f64>>>,
    /// First-order strain tables of the descriptor legs (a cell only).
    strain: Option<StrainDrivers>,
    projectors: AcpProjectors,
    scales: DiatomicChannelScales,
    /// The fixed-centre shell-pair blocks of a molecule, built on first use
    /// by default (`super::static_blocks`).
    static_blocks: std::sync::OnceLock<Option<super::static_blocks::StaticBlocks>>,
    /// Enabled by default. The cached contractions can change summation order;
    /// numerical and derivative gates, not bit identity, certify this path.
    /// Tests can disable them to retain an independent Taylor reference.
    use_static_blocks: bool,
}

/// One descriptor leg's SECOND strain table for one atom,
/// `[α][β][γ][δ] = ∂²x/∂ε_αβ ∂ε_γδ` (parameter-direction frozen-Fock derivatives).
type StrainSecondDerivative = [[[[f64; 3]; 3]; 3]; 3];

/// The production STRAIN drivers of the descriptor legs on a cell:
/// `∂q_EEQ/∂ε`, `∂CN_basis/∂ε`, `∂CN^H0/∂ε` — one `3×3` per atom, the SAME
/// tables `calculator::periodic_stress` and
/// `response::strain_response::strain_overlap_derivatives` contract — and
/// since parameter-direction frozen-Fock derivatives their SECOND derivatives, which is what lifts a
/// pure-strain seed's [`SeededGeometry::driver_order`] from 1 to 2.
struct StrainDrivers {
    q: Vec<[[f64; 3]; 3]>,
    /// `None` when the option-selected basis CN form has no production
    /// strain table (the logistic q-vSZP basis CN).
    cn_basis: Option<Vec<[[f64; 3]; 3]>>,
    cn_h0: Vec<[[f64; 3]; 3]>,
    /// Everything the SECOND and CROSS tables need, kept so they can be built
    /// LAZILY: three `Jet<6, 2, 28>` EEQ-BC assemblies for the second tables
    /// and `3·nat` for the cross ones is real work, and only a seed that
    /// actually asks for `|α| = 2` needs them (every first-order strain seed
    /// — `F^(ε)`, the analytic stress — must not pay for it).
    second_inputs: StrainSecondInputs,
    second: std::sync::OnceLock<StrainSecondTables>,
    cross: std::sync::OnceLock<StrainCrossTables>,
}

/// The inputs of [`StrainDrivers`]'s lazy second tables.
struct StrainSecondInputs {
    molecule: Molecule,
    cell: Lattice,
    rcov_gxtb: Vec<f64>,
    rcov_qvszp: Vec<f64>,
    use_mctc_erf_basis_cn: bool,
    use_global_basis_cn: bool,
    eeqbc: crate::formula::Eeqbc2025Input,
}

/// The order-2 strain tables of the descriptor legs (parameter-direction frozen-Fock derivatives).
struct StrainSecondTables {
    /// `∂²q_EEQ/∂ε∂ε` — the `JetLinearSolve` implicit-function chain of
    /// `formula::eeqbc::eeqbc2025_charge_strain_second_derivatives_periodic`.
    q: Vec<StrainSecondDerivative>,
    /// `∂²CN_basis/∂ε∂ε`; `None` exactly when `StrainDrivers::cn_basis` is.
    cn_basis: Option<Vec<StrainSecondDerivative>>,
    /// `∂²CN^H0/∂ε∂ε` —
    /// `coordination::periodic_coordination_strain_second_derivatives`.
    cn_h0: Vec<StrainSecondDerivative>,
}

/// The MIXED `(R, ε)` cross tables of the descriptor legs (mixed strain-displacement descriptor derivatives):
/// `∂²x_i/∂R_{kγ} ∂ε_{αβ}`, indexed `[atom][3·nat][α][β]`. These are what a
/// MIXED direction set needs at `|α| = 2` — the pure `(R, R)` and `(ε, ε)`
/// blocks of such a set come from the Cartesian and strain second tables it
/// already has.
struct StrainCrossTables {
    /// `∂²q_EEQ/∂R∂ε` — the `JetLinearSolve` chain of
    /// `formula::eeqbc::eeqbc2025_charge_mixed_strain_derivatives_periodic`.
    q: Vec<Vec<[[f64; 3]; 3]>>,
    /// `∂²CN_basis/∂R∂ε`; `None` exactly when `StrainDrivers::cn_basis` is.
    cn_basis: Option<Vec<Vec<[[f64; 3]; 3]>>>,
    /// `∂²CN^H0/∂R∂ε` —
    /// `coordination::periodic_coordination_mixed_strain_derivatives`.
    cn_h0: Vec<Vec<[[f64; 3]; 3]>>,
}

/// One seeded direction's leg on the descriptor tables.
enum DescriptorLeg {
    /// Contract the Cartesian driver tables with this `3N` tangent (a
    /// Cartesian direction, the zero tangent of a field, or a molecular
    /// strain, which is the pattern `ε·r⁰`).
    Cartesian(Vec<f64>),
    /// Contract the strain tables with this tensor (a strain on a cell).
    Strain([[f64; 3]; 3]),
    /// A parameter direction's FIRST-ORDER descriptor tangents (the parameter-direction Jet seed
    /// step 3): `∂q_EEQ/∂p`, `∂CN_basis/∂p`, `∂CN^{H0}/∂p` per atom, in the
    /// direction the seed carries (`d/dχ_B` for the additive χ class, the
    /// log direction `r_cov·d/dr_cov` for the multiplicative radius class).
    /// No second table: a Param leg keeps the seed at `driver_order = 1`.
    Param(ParamDescriptorTables),
}

/// The option-selected q-vSZP BASIS coordination form, recorded at build
/// time for the Route-A seed (design §1.4(b)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BasisCnForm {
    /// The default MCTC-erf count over `qvszp_cov_radius` sums.
    MctcErf,
    /// The global g-xTB erf count (`use_global_coordination_for_qvszp_basis_cn`).
    Global,
    /// The logistic form (`coordination_steepness`, `qvszp_basis_cn_pair_cutoff`).
    Logistic,
}

/// What the Route-A seed needs to recompute the descriptors and the
/// contraction from the parameter view instead of from the tables.
#[derive(Clone, Copy, Debug)]
struct RouteAInputs {
    basis_cn: BasisCnForm,
    /// `use_h0_scaled_qvszp_basis_response`: the RAW basis uses the
    /// H0-scaled `(k0, k2, k3)` too.
    use_h0_scaled_qvszp_basis_response: bool,
    /// A probe override (`basis_qeff_override`,
    /// `h0_shell_coordination_override`) replaces the production chain; Route
    /// A refuses rather than reproduce a probe.
    probe_override: bool,
    /// `iterate_qvszp_basis_charges`: the iterated basis is not the cold
    /// EEQ-BC chain Route A differentiates.
    iterate_basis_charges: bool,
}

impl RouteAInputs {
    fn from_options(options: &GeneratedScfOptions) -> Self {
        Self {
            basis_cn: if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
                BasisCnForm::MctcErf
            } else if options.use_global_coordination_for_qvszp_basis_cn {
                BasisCnForm::Global
            } else {
                BasisCnForm::Logistic
            },
            use_h0_scaled_qvszp_basis_response: options.use_h0_scaled_qvszp_basis_response,
            probe_override: options.basis_qeff_override.is_some()
                || options.h0_shell_coordination_override.is_some(),
            iterate_basis_charges: options.iterate_qvszp_basis_charges,
        }
    }
}

/// `|a − b|` for two Jet-valued points: `√(Σ (a_k − b_k)²)` in the production
/// accumulation order of the coordination loops (`(d₀² + d₁²) + d₂²`, then
/// one `sqrt`).
fn route_a_distance<J: Scalar>(a: &[J; 3], b: &[J; 3]) -> J
where
    f64: LhsOps<J>,
{
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let r2 = d0 * d0 + d1 * d1 + d2 * d2;
    r2.sqrt()
}

/// The per-atom first-order descriptor tangents of one parameter direction.
#[derive(Clone, Debug, PartialEq)]
struct ParamDescriptorTables {
    q: Vec<f64>,
    cn_basis: Vec<f64>,
    cn_h0: Vec<f64>,
}

use crate::threads::initialize_parallel_cache;

impl CartesianOverlapSeed {
    /// Build the shells and drivers for `molecule` (molecular or periodic).
    ///
    /// # Errors
    /// Any parameter or driver failure.
    pub fn build(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Result<Self> {
        let context = RawOverlapHessianContext::build(parameters, molecule, options, 0.0)?;
        let positions = molecule
            .atoms()
            .iter()
            .map(|atom| atom.position)
            .collect::<Vec<_>>();
        let nat = positions.len();
        let ndof = 3 * nat;
        // The SAME driver selection `RawOverlapHessianContext::build` makes:
        // the q-vSZP basis CN form is option-selected, and the basis charge is
        // the EEQ-BC 2025 solve.
        let cn = basis_coordination(parameters, molecule, options)?.values;
        // The SHIFTED descriptors (an installed NN model moves χ and the
        // general-CN radii): the same builders the production state uses.
        // The H0 shell-level driver: the global g-xTB erf CN, periodic-aware
        // in value, first derivative and atom Hessian (periodic Γ Hessian step 1).
        let q = crate::integrals::eeqbc2025_basis_charges_with_shifts(
            parameters,
            molecule,
            options.nn_shift_view(),
        )?;
        let cn_h0_result = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            parameters,
            molecule,
            options.nn_shift_view(),
        )?;
        let dcn_h0: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| cn_h0_result.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        let mut d2cn_h0 = Vec::with_capacity(nat);
        for atom in 0..nat {
            let mut hessian = Matrix::zeros(ndof, ndof);
            // With the same NN radius shifts as the value and first
            // derivative above (a table seed reads all three together).
            crate::hessian::analytic::coordination_number_atom_hessian_with_shifts(
                molecule,
                parameters,
                options.nn_shift_view(),
                atom,
                &mut hessian,
            )?;
            d2cn_h0.push(
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| hessian[(a, b)]).collect())
                    .collect(),
            );
        }

        let (cell, images, strain) = match molecule.cell() {
            None => (None, vec![[0, 0, 0]], None),
            Some(cell) => {
                let images = lattice_translations_within(
                    cell,
                    periodic_band_cutoff(context.shells()),
                    crate::periodic::pair_margin(cell, molecule.atoms()),
                )?
                .iter()
                .map(|image| image.n)
                .collect();
                let strain = StrainDrivers::build(parameters, molecule, cell, options)?;
                (Some(cell.clone()), images, Some(strain))
            }
        };
        let projectors = AcpProjectors::enumerate(parameters, molecule, options);
        Ok(Self {
            context,
            parameters: parameters.clone(),
            molecule: molecule.clone(),
            nn_shifts: options.nn_shifts.clone(),
            route_a: RouteAInputs::from_options(options),
            positions,
            cell,
            images,
            q,
            cn,
            cn_h0: cn_h0_result.values,
            dcn_h0,
            d2cn_h0,
            strain,
            projectors,
            scales: options.diatomic_scales,
            static_blocks: std::sync::OnceLock::new(),
            use_static_blocks: true,
        })
    }

    /// Test-only independent reference; production always permits the cache.
    #[cfg(test)]
    pub(crate) fn disable_static_blocks(&mut self) {
        self.use_static_blocks = false;
    }

    /// The fixed-centre shell-pair blocks (`super::static_blocks`), built on
    /// first use: `None` when disabled by a test, on a cell, over the byte budget, or
    /// when a kernel refuses a pair (the builders' own Taylor route then
    /// reports it).
    pub(crate) fn static_blocks(&self) -> Option<&super::static_blocks::StaticBlocks> {
        if !self.use_static_blocks || self.cell.is_some() {
            return None;
        }
        initialize_parallel_cache(&self.static_blocks, || {
            super::static_blocks::StaticBlocks::build(self.shells(), &self.projectors, self.scales)
                .ok()
                .flatten()
        })
        .as_ref()
    }

    /// The active ACP projectors of this seed (production enumeration).
    pub fn projectors(&self) -> &AcpProjectors {
        &self.projectors
    }

    /// The base cell, if any.
    pub fn cell(&self) -> Option<&Lattice> {
        self.cell.as_ref()
    }

    /// The production q-vSZP shells this seed was built with.
    pub(crate) fn shells(&self) -> &[ShellBasis] {
        self.context.shells()
    }

    /// The SHIFTED parameter view the seed's descriptors are built from.
    pub(crate) fn view(&self) -> crate::parameters::GxtbParameterView<'_> {
        self.parameters.gxtb_with_shifts(self.shift_view())
    }

    /// Whether the q-vSZP basis coordination number IS the g-xTB erf `CN^H0`
    /// (the `use_global_coordination_for_qvszp_basis_cn` form).
    pub(crate) fn basis_cn_is_h0(&self) -> bool {
        self.route_a.basis_cn == BasisCnForm::Global
    }

    /// The base EEQ-BC basis charges `q_EEQ` (per atom).
    pub(crate) fn base_q_eeq(&self) -> &[f64] {
        &self.q
    }

    /// The base q-vSZP basis coordination numbers (per atom).
    pub(crate) fn base_cn_basis(&self) -> &[f64] {
        &self.cn
    }

    /// The base g-xTB erf `CN^H0` (per atom).
    pub(crate) fn base_cn_h0(&self) -> &[f64] {
        &self.cn_h0
    }

    /// The SHIFTED EEQ-BC input the seed's `q_EEQ` solves.
    pub(crate) fn eeq_input(&self) -> Result<crate::formula::Eeqbc2025Input> {
        crate::integrals::eeqbc2025_basis_input_with_shifts(
            &self.parameters,
            &self.molecule,
            self.shift_view(),
        )
    }

    /// The diatomic channel scales of the options this seed was built with.
    pub fn scales(&self) -> DiatomicChannelScales {
        self.scales
    }

    /// The overlap-Hessian context (the REFERENCE side of the Jet matrix builder gates, and
    /// the production `q_EEQ` second-derivative table of the NN-xTB path
    /// Hessian).
    pub(crate) fn context(&self) -> &RawOverlapHessianContext {
        &self.context
    }

    /// A [`JetElementBuilder`] over this seed's shells and the given seeded
    /// geometry — the public constructor (`ShellBasis` is crate-internal, so
    /// `JetElementBuilder::new` cannot be).
    ///
    /// # Errors
    /// Everything `JetElementBuilder::new` refuses: an unimplemented
    /// [`MatrixKind`], a coefficient list that does not match the shells, a
    /// shell whose atom is outside the seeded positions, an inconsistent
    /// periodic geometry.
    pub fn builder<'a, const D: usize, const ORDER: usize, const N: usize>(
        &'a self,
        geometry: &'a SeededGeometry<Jet<D, ORDER, N>>,
        kind: MatrixKind,
    ) -> Result<JetElementBuilder<'a, D, ORDER, N>> {
        JetElementBuilder::new(
            self.shells(),
            geometry,
            kind,
            self.scales,
            self.projectors.clone(),
            self.static_blocks(),
        )
    }

    /// AO dimension.
    pub fn nao(&self) -> usize {
        self.context.nao()
    }

    /// Seed a [`SeededGeometry`] for `dirs`.
    ///
    /// Positions come from `crate::jet::seed::seed`; the descriptor legs are
    /// the production drivers contracted with the direction tangents,
    ///
    /// ```text
    ///   Δq_i(t) = Σ_d t_d (Σ_a q_i,a s_{d,a})
    ///           + ½ Σ_{d,e} t_d t_e (Σ_ab q_i,ab s_{d,a} s_{e,b})
    /// ```
    ///
    /// (and the same for `CN`), built with Jet arithmetic so that every
    /// higher-order coefficient is exactly zero rather than approximately so.
    /// The coefficients then compose the q-vSZP first and second response
    /// tables with those Jets — exact through second order, which is what
    /// [`SeededGeometry::driver_order`] reports.
    ///
    /// On a cell a STRAIN direction seeds the lattice rows (so every image
    /// translation is a Jet) and contracts the descriptor legs with the
    /// production strain tables instead. Since parameter-direction frozen-Fock derivatives (pure strain)
    /// and mixed strain-displacement descriptor derivatives (mixed `(R, ε)`) those tables reach SECOND order, so a
    /// periodic seed is exact to order 2 in its descriptor legs whatever the
    /// mix of directions — `driver_order` records it, and the order-2 tables
    /// are built lazily so a first-order seed never pays for them. A strain
    /// direction on a molecule is the Cartesian pattern `ε·r⁰` and keeps
    /// order 2.
    ///
    /// # Errors
    /// `dirs.len() != D` or `dirs.order() > ORDER`; a direction whose tangent
    /// is refused (parameter, magnetic, spin); a strain direction on a cell
    /// whose option-selected basis CN form has no production strain table
    /// (the logistic q-vSZP CN); a shell without a second-order response
    /// table when one is needed.
    pub fn seed<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        dirs: &JetDirections,
    ) -> Result<SeededGeometry<Jet<D, ORDER, N>>> {
        if dirs.len() != D {
            return Err(GxtbError::DimensionMismatch {
                context: "Jet overlap seed".to_string(),
                expected: format!("{D} directions (one per Jet variable)"),
                actual: format!("{} directions", dirs.len()),
            });
        }
        if dirs.order() > ORDER {
            return Err(GxtbError::InvalidInput(format!(
                "Jet overlap seed: the direction set asks for order {} from a Jet truncated at \
                 order {ORDER}",
                dirs.order()
            )));
        }
        // Parameters that follow the geometry have no descriptor tables; the
        // value chains of Route A carry them, and carry every order.
        if self.follows_geometry(dirs) {
            return self.seed_route_a(dirs);
        }
        let nat = self.positions.len();
        let ndof = 3 * nat;
        let lattice_rows = self.cell.as_ref().map(|cell| *cell.vectors());
        let seeded = seed::seed::<D, ORDER, N>(&self.positions, lattice_rows, dirs.dirs())?;

        // One descriptor leg per direction: the `3N` tangent for the Cartesian
        // driver tables, or the strain tensor for the strain tables.
        let mut legs = Vec::with_capacity(D);
        for direction in dirs.dirs() {
            // The typed refusals (parameter, magnetic, spin) fire here.
            let tangent = direction.tangent(&self.positions, lattice_rows.as_ref())?;
            match (direction, &self.cell) {
                (Direction::Strain(strain), Some(_)) => {
                    let strain_drivers = self.strain.as_ref().ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "Jet overlap seed: a cell without strain drivers".to_string(),
                        )
                    })?;
                    if strain_drivers.cn_basis.is_none() {
                        return Err(GxtbError::NotImplemented {
                            feature: "the periodic strain seed of the LOGISTIC q-vSZP basis \
                                      coordination number (no production strain table exists \
                                      for that form; the default MCTC-erf and the global erf \
                                      forms are seeded)"
                                .to_string(),
                            // the periodic Jet seed and not the periodic Jet seed: the stage vocabulary is an
                            // uppercase head with an optional `-SUFFIX`
                            // (the open-shell frozen-kernel engine, the surface-wiring backlog), and `error.rs`'s stage audit
                            // enforces exactly that shape so a free-form
                            // "later" cannot read as a roadmap stage.
                            stage: "the periodic Jet seed (design §1.3 (the periodic and strain Jet seeds), the periodic Jet builder)".to_string(),
                        });
                    }
                    legs.push(DescriptorLeg::Strain(*strain));
                }
                (Direction::Param { class, index }, cell)
                    if *class == seed::PARAM_EEQBC_CHI
                        || *class == seed::PARAM_CN_COVALENT_RADIUS =>
                {
                    if cell.is_some() {
                        return Err(GxtbError::NotImplemented {
                            feature: format!(
                                "the {class} parameter direction on a periodic cell (its \
                                 image-summed descriptor tables are not built)"
                            ),
                            stage: "the parameter-direction Jet seed (design §1.3)".to_string(),
                        });
                    }
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet parameter direction {class}[{index}]: only {nat} atoms"
                        )));
                    }
                    legs.push(DescriptorLeg::Param(
                        self.param_descriptor_tables(class, *index)?,
                    ));
                }
                _ => {
                    let mut flat = vec![0.0f64; ndof];
                    for (atom, vector) in tangent.positions.iter().enumerate() {
                        for axis in 0..3 {
                            flat[3 * atom + axis] = vector[axis];
                        }
                    }
                    legs.push(DescriptorLeg::Cartesian(flat));
                }
            }
        }
        let variables: [Jet<D, ORDER, N>; D] =
            std::array::from_fn(|d| Jet::<D, ORDER, N>::variable(0.0, d));
        let strain = self.strain.as_ref();

        // The order-2 tables are built ONLY when a seed actually reaches
        // degree 2: the strain-second ones cost three Jet EEQ-BC assemblies
        // and the mixed cross ones `3·nat`. A MIXED set needs BOTH (its
        // `(ε, ε)` pairs still read the second tables), a pure-strain set
        // only the second ones.
        let all_strain_legs = legs
            .iter()
            .all(|leg| matches!(leg, DescriptorLeg::Strain(_)));
        let any_strain_leg = legs
            .iter()
            .any(|leg| matches!(leg, DescriptorLeg::Strain(_)));
        let mixed_legs = any_strain_leg && !all_strain_legs;
        let strain_second = match (ORDER >= 2 && (all_strain_legs || mixed_legs), strain) {
            (true, Some(drivers)) => Some(drivers.second()?),
            _ => None,
        };
        let strain_cross = match (ORDER >= 2 && mixed_legs, strain) {
            (true, Some(drivers)) => Some(drivers.cross()?),
            _ => None,
        };
        let q_eeq = self.seed_driver::<D, ORDER, N>(
            &self.q,
            self.context.basis_charge_derivatives(),
            self.context.basis_charge_second_derivatives(),
            strain.map(|s| s.q.as_slice()),
            strain_second.map(|s| s.q.as_slice()),
            strain_cross.map(|s| s.q.as_slice()),
            &legs,
            &variables,
            |tables| &tables.q,
        )?;
        let cn_basis = self.seed_driver::<D, ORDER, N>(
            &self.cn,
            self.context.basis_cn_derivatives(),
            self.context.basis_cn_second_derivatives(),
            strain.and_then(|s| s.cn_basis.as_deref()),
            strain_second.and_then(|s| s.cn_basis.as_deref()),
            strain_cross.and_then(|s| s.cn_basis.as_deref()),
            &legs,
            &variables,
            |tables| &tables.cn_basis,
        )?;
        let cn_h0 = self.seed_driver::<D, ORDER, N>(
            &self.cn_h0,
            &self.dcn_h0,
            &self.d2cn_h0,
            strain.map(|s| s.cn_h0.as_slice()),
            strain_second.map(|s| s.cn_h0.as_slice()),
            strain_cross.map(|s| s.cn_h0.as_slice()),
            &legs,
            &variables,
            |tables| &tables.cn_h0,
        )?;

        let mut coefficients = Vec::with_capacity(self.shells().len());
        for shell in self.shells() {
            let atom = shell.atom_index;
            let dq = q_eeq[atom] - self.q[atom];
            let dcn = cn_basis[atom] - self.cn[atom];
            let raw = compose_coefficients(
                &shell.response.coeff,
                &shell.response.dcoeff_dq,
                &shell.response.dcoeff_dcn,
                shell.second_response.as_ref(),
                dq,
                dcn,
            );
            let h0 = compose_coefficients(
                &shell.h0_response.coeff,
                &shell.h0_response.dcoeff_dq,
                &shell.h0_response.dcoeff_dcn,
                shell.h0_second_response.as_ref(),
                dq,
                dcn,
            );
            coefficients.push(ShellCoefficients { raw, h0 });
        }
        // design §1.3 (the parameter-direction Jet seed) step 1: parameter directions on the two EXPONENT
        // classes. The seed carries the log direction `1 + t` on the targeted
        // exponents; the H0 contraction of the targeted shell is re-normalized
        // over the Jet metric of its scaled exponents (the production
        // `h0_response.coeff` is `raw/√(rawᵀ M(h0_exponents) raw)`, and `raw`
        // does not depend on the exponents). A parameter direction may not be
        // mixed with a geometry / strain / field direction in this step: the
        // table-composed coefficients above and the metric-recomputed ones
        // are two routes to the same shell, and combining them needs the raw
        // coefficient chain `c0 + c1·q_eff(t)` as a Jet, which the shells do
        // not store (a typed refusal, never a silently truncated mixed term).
        let nshell = self.shells().len();
        let mut h0_exponent_scale = vec![Jet::<D, ORDER, N>::constant(1.0); nshell];
        let mut acp_exponent_scale =
            vec![Jet::<D, ORDER, N>::constant(1.0); self.projectors.specs.len()];
        let param_count = dirs
            .dirs()
            .iter()
            .filter(|direction| matches!(direction, Direction::Param { .. }))
            .count();
        if param_count > 0 && param_count != D {
            return Err(GxtbError::NotImplemented {
                feature: "a parameter Jet direction mixed with geometry, strain or field \
                          directions in one seed (the metric-recomputed and the \
                          table-composed contraction coefficients would have to be combined \
                          through the raw coefficient chain, which the shells do not carry)"
                    .to_string(),
                stage: "the parameter-direction Jet seed (design §1.3)".to_string(),
            });
        }
        for (d, direction) in dirs.dirs().iter().enumerate() {
            let Direction::Param { class, index } = direction else {
                continue;
            };
            match *class {
                seed::PARAM_QVSZP_EXPONENT_SCALE => {
                    let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
                    let (atom, shell0) = (index / per_atom, index % per_atom);
                    let shell_index = self
                        .shells()
                        .iter()
                        .position(|shell| shell.atom_index == atom && shell.shell0 == shell0)
                        .ok_or_else(|| {
                            GxtbError::InvalidInput(format!(
                                "Jet parameter direction qvszp_exponent_scale[{index}]: atom \
                                 {atom} carries no shell {shell0} in this basis"
                            ))
                        })?;
                    h0_exponent_scale[shell_index] += variables[d];
                    let shell = &self.shells()[shell_index];
                    let exponents: Vec<Jet<D, ORDER, N>> = shell
                        .h0_exponents
                        .iter()
                        .map(|exponent| {
                            Jet::<D, ORDER, N>::constant(*exponent) * h0_exponent_scale[shell_index]
                        })
                        .collect();
                    let metric =
                        primitive_metric_jet(&exponents, shell.angular_momentum, shell.center)?;
                    let raw: Vec<Jet<D, ORDER, N>> = shell
                        .h0_response
                        .raw
                        .iter()
                        .map(|value| Jet::<D, ORDER, N>::constant(*value))
                        .collect();
                    coefficients[shell_index].h0 =
                        crate::formula::qvszp::normalize_with_jet_metric(&raw, &metric)?;
                }
                seed::PARAM_ACP_PROJECTOR_EXPONENT => {
                    let mut hit = 0usize;
                    for (projector, spec) in self.projectors.specs.iter().enumerate() {
                        if spec.atom_index == *index {
                            acp_exponent_scale[projector] += variables[d];
                            hit += 1;
                        }
                    }
                    if hit == 0 {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet parameter direction acp_projector_exponent[{index}]: atom \
                             {index} carries no ACP projector (no exponent to seed)"
                        )));
                    }
                }
                seed::PARAM_EEQBC_CHI | seed::PARAM_CN_COVALENT_RADIUS => {
                    // Seeded through the descriptor legs above: nothing on
                    // the exponents.
                }
                other => {
                    return Err(GxtbError::NotImplemented {
                        feature: format!(
                            "the parameter Jet direction of class `{other}` (not a class the \
                             Jet builder seeds)"
                        ),
                        stage: "the parameter-direction Jet seed (design §1.3)".to_string(),
                    });
                }
            }
        }
        let second_tables = self
            .shells()
            .iter()
            .all(|shell| shell.second_response.is_some() && shell.h0_second_response.is_some());
        // Since parameter-direction frozen-Fock derivatives a PURE-strain periodic seed has second-order
        // descriptor tables too (`StrainDrivers::{q, cn_*}` second tables), and
        // since mixed strain-displacement descriptor derivatives a MIXED (R, ε) set has the CROSS table `∂²x/∂R ∂ε`
        // as well — so both are exact to order 2 like a Cartesian seed. A
        // mixed set can only arise with a strain leg on a cell, which already
        // required the strain drivers above, so the cross tables are always
        // buildable where they are needed and their construction errors
        // propagate from `drivers.cross()` rather than silently downgrading
        // the order. What still caps the order at 1 is a shell without its
        // second RESPONSE table, and both exits then refuse an `|α| = 2` read
        // rather than returning a truncated number.
        let any_param_leg = legs
            .iter()
            .any(|leg| matches!(leg, DescriptorLeg::Param(_)));
        let driver_order = if second_tables && !any_param_leg {
            2
        } else {
            1
        };
        Ok(SeededGeometry {
            positions: seeded.positions,
            lattice: seeded.lattice,
            cell: self.cell.clone(),
            images: self.images.clone(),
            cn_basis,
            cn_h0,
            q_eeq,
            coefficients,
            h0_exponent_scale,
            acp_exponent_scale,
            driver_order,
            parameters: ParameterSeeds::default(),
            field: field_jet::<D, ORDER, N>(dirs),
        })
    }

    /// The first-order descriptor tangents of the parameter direction
    /// `class[index]` (the parameter-direction Jet seed step 3): `eeqbc_chi` moves the EEQ-BC basis
    /// charges (`∂q/∂χ_B`, an affine right-hand side — exact) and nothing
    /// else; `cn_covalent_radius` moves the general erf coordination number
    /// (`r_cov,B·∂CN^{H0}/∂r_cov,B`, the log direction of a multiplicative
    /// class) and nothing else — the q-vSZP basis CN reads its own radius
    /// table (`qvszp_cov_radius`) and the EEQ-BC its own (`eeqbc_cov_radii`),
    /// neither of which is this class (checked against the production
    /// builders, which is what the parameter-direction Jet seed gates measure).
    fn param_descriptor_tables(&self, class: &str, index: usize) -> Result<ParamDescriptorTables> {
        let nat = self.positions.len();
        let zeros = || vec![0.0; nat];
        match class {
            seed::PARAM_EEQBC_CHI => {
                let input = crate::integrals::eeqbc2025_basis_input_with_shifts(
                    &self.parameters,
                    &self.molecule,
                    self.shift_view(),
                )?;
                let table = crate::formula::eeqbc::eeqbc2025_chi_derivatives(&input)?;
                Ok(ParamDescriptorTables {
                    q: table[index].clone(),
                    cn_basis: zeros(),
                    cn_h0: zeros(),
                })
            }
            seed::PARAM_CN_COVALENT_RADIUS => {
                let table =
                    crate::coordination::gxtb_erf_coordination_rcov_derivatives_with_shifts(
                        &self.parameters,
                        &self.molecule,
                        self.shift_view(),
                    )?;
                let z = self.molecule.atoms()[index].atomic_number;
                let rcov = self
                    .parameters
                    .gxtb_with_shifts(self.shift_view())
                    .cn_rcov_for_atom(z, index)?;
                Ok(ParamDescriptorTables {
                    q: zeros(),
                    cn_basis: zeros(),
                    cn_h0: table[index].iter().map(|d| rcov * d).collect(),
                })
            }
            other => Err(GxtbError::InvalidInput(format!(
                "no descriptor tables for the parameter class `{other}`"
            ))),
        }
    }

    /// design §1.4(b) **Route A**: the descriptors and the contraction
    /// coefficients computed as Jets DIRECTLY from the `Scalar`-generic value
    /// kernels of the first Jet slice–the generic q-vSZP value path, over the seeded positions and parameter
    /// variables — no driver table, no composed coefficient.
    ///
    /// * `CN^{H0}(t)`: the general erf count over `r(t)` and, under a
    ///   `cn_covalent_radius` direction, over `r_cov,B·(1 + t)`.
    /// * `CN^{basis}(t)`: the option-selected form (MCTC-erf over
    ///   `qvszp_cov_radius`; the global form is `CN^{H0}`).
    /// * `q_EEQ(t)`: the generic EEQ-BC value path chain — `eeqbc_cn_qloc` → `assemble_eeqbc_system`
    ///   → [`JetLinearSolve`](crate::jet::linear::JetLinearSolve) with the
    ///   production value solution — and, under an `eeqbc_chi` direction, the
    ///   right-hand side (affine in χ; the matrix is χ-free) carries the Jet
    ///   variable as the exact difference of two assemblies.
    /// * the coefficients: `q_eff = qvszp_qeff_value(q, CN)`, `raw = c0 +
    ///   c1·q_eff`, metric normalization — the raw basis over its constant
    ///   metric, the H0 basis over the Jet metric of its (possibly scaled)
    ///   exponents, exactly `qvszp_response_required`'s lookups.
    ///
    /// Consequences: `driver_order = ORDER` (there is no table to cap it — a
    /// `Jet<3, 3, 20>` seed carries `∂³q/∂R³`), and a parameter direction MAY
    /// be mixed with geometry directions. The value slots are the table
    /// seed's bit for bit (same value kernels, gated), orders 1–2 agree with
    /// the tables to round-off (gated), order 3 is gated against a Richardson
    /// difference of the tables.
    ///
    /// # On a cell (the periodic Jet seed)
    /// Every descriptor becomes an IMAGE SUM over the SAME image set its
    /// production table uses, enumerated on the base `f64` cell and held fixed
    /// (design §1.4(e), the `first_slice` convention):
    /// * `CN^{H0}`: `periodic_coordination_sum`'s ordered `(image, i, j)` walk
    ///   at `GXTB_ERF_CN_CUTOFF` with the home self-pair skipped — self-images
    ///   contribute to the value and to the strain legs, and cancel in the
    ///   Cartesian ones on their own (both endpoints move together), which is
    ///   why nothing here special-cases them;
    /// * `CN^{basis}`: the same walk at `QVSZP_BASIS_CN_PERIODIC_CUTOFF` for
    ///   the MCTC-erf form (the global form is `CN^{H0}`);
    /// * `q_EEQ`: the Γ-folded `(nat + 1)` system of
    ///   `formula::eeqbc::assemble_periodic_eeqbc_system` over
    ///   `eeqbc_periodic_images`, solved by
    ///   [`JetLinearSolve`](crate::jet::linear::JetLinearSolve) at any order
    ///   on the production periodic value solution.
    ///
    /// The lattice rows are seeded as well, so under a STRAIN direction the
    /// translations `T = n·A(ε)` are Jets and the cell deforms with the
    /// nuclei; under a Cartesian direction they are exact constants. The
    /// contraction coefficients are unchanged — they read only the per-atom
    /// descriptors — so `driver_order = ORDER` on a cell too, Cartesian,
    /// strain or mixed.
    ///
    /// # Errors
    /// `dirs.len() != D`, `dirs.order() > ORDER`; the logistic basis-CN form;
    /// a probe override or the iterated basis; a parameter class the seed
    /// cannot place (the mechanism-A classes have no matrix-element
    /// dependence); a direction whose tangent is refused (magnetic, spin).
    pub fn seed_route_a<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        dirs: &JetDirections,
    ) -> Result<SeededGeometry<Jet<D, ORDER, N>>> {
        self.seed_route_a_with_parameters(dirs, &[])
    }

    /// Compose nuclear directions with parameter Taylor increments at the
    /// same shifted base point. Additive classes carry delta-p; multiplicative
    /// classes carry p(t)/p(0)-1, including their second-order coefficients.
    pub(crate) fn seed_route_a_with_parameters<
        const D: usize,
        const ORDER: usize,
        const N: usize,
    >(
        &self,
        dirs: &JetDirections,
        extra: &[(&'static str, usize, Jet<D, ORDER, N>)],
    ) -> Result<SeededGeometry<Jet<D, ORDER, N>>> {
        type Refused = GxtbError;
        let _profile = crate::profiler::profile_scope("jet.seed_route_a");
        if dirs.len() != D {
            return Err(GxtbError::DimensionMismatch {
                context: "Jet Route-A seed".to_string(),
                expected: format!("{D} directions (one per Jet variable)"),
                actual: format!("{} directions", dirs.len()),
            });
        }
        if dirs.order() > ORDER {
            return Err(GxtbError::InvalidInput(format!(
                "Jet Route-A seed: the direction set asks for order {} from a Jet truncated \
                 at order {ORDER}",
                dirs.order()
            )));
        }
        if self.route_a.probe_override {
            return Err(GxtbError::InvalidInput(
                "Jet Route-A seed: a probe override (basis_qeff_override / \
                 h0_shell_coordination_override) replaces the production descriptor chain"
                    .to_string(),
            ));
        }
        if self.route_a.iterate_basis_charges {
            return Err(GxtbError::InvalidInput(
                "Jet Route-A seed: the iterated q-vSZP basis charges are not the cold EEQ-BC \
                 chain the seed differentiates"
                    .to_string(),
            ));
        }
        if self.route_a.basis_cn == BasisCnForm::Logistic {
            return Err(Refused::NotImplemented {
                feature: "the Route-A seed of the LOGISTIC q-vSZP basis coordination number \
                          (the default MCTC-erf and the global erf forms are seeded)"
                    .to_string(),
                stage: "nuclear frozen-Fock derivatives (design §1.4(b) Route A)".to_string(),
            });
        }
        let nat = self.positions.len();
        // On a cell the lattice rows are seeded too, so a strain direction
        // deforms every image translation `T = n·A(ε)` — without that the
        // EEQ-BC image sum and both CN image sums would be missing the lattice
        // half of the deformation (the periodic and strain Jet seeds finding, `assemble_periodic_eeqbc_
        // system`'s doc).
        let lattice_rows = self.cell.as_ref().map(|cell| *cell.vectors());
        let seeded = seed::seed::<D, ORDER, N>(&self.positions, lattice_rows, dirs.dirs())?;
        let positions = &seeded.positions;
        let seeded_lattice = seeded.lattice.as_ref();
        let variables: [Jet<D, ORDER, N>; D] =
            std::array::from_fn(|d| Jet::<D, ORDER, N>::variable(0.0, d));
        let view = self.parameters.gxtb_with_shifts(self.shift_view());
        let shells = self.shells();
        let nshell = shells.len();

        // --- the parameter variables, placed where their class enters ------
        let mut rcov_h0: Vec<Jet<D, ORDER, N>> = Vec::with_capacity(nat);
        for (atom_index, atom) in self.molecule.atoms().iter().enumerate() {
            let z = atom.atomic_number;
            let radius = view.cn_rcov_for_atom(z, atom_index)?;
            if !(radius.is_finite() && radius > 0.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "Jet Route-A seed: the CN covalent radius of Z={z} must be positive and \
                     finite, got {radius}"
                )));
            }
            rcov_h0.push(Jet::<D, ORDER, N>::constant(radius));
        }
        let mut chi_directions: Vec<(usize, Jet<D, ORDER, N>)> = Vec::new();
        let mut h0_exponent_scale = vec![Jet::<D, ORDER, N>::constant(1.0); nshell];
        let mut h0_scaled_shell = vec![false; nshell];
        let mut acp_exponent_scale =
            vec![Jet::<D, ORDER, N>::constant(1.0); self.projectors.specs.len()];
        // The mechanism-A parameter tables (the analytic force-loss adjoint). Each stays `None`
        // until a direction of its class asks for it, so an unseeded run
        // carries no extra term at all.
        let mut parameters = ParameterSeeds::<Jet<D, ORDER, N>>::default();
        // The two factors of `γ3_s = Γ_A · K_{shell0(s)}`: the per-atom
        // `hubbard_derivs` increment `δΓ_A` and the global `tb3_kshell` log
        // increment `δK_l`, collected first and combined after the loop so
        // that the mixed term `δΓ_A·K_l·δK_l` is not lost.
        let mut gamma3_atom_delta: Option<Vec<Jet<D, ORDER, N>>> = None;
        let mut gamma3_kshell_delta: Option<Vec<Jet<D, ORDER, N>>> = None;
        let shell_of_index = |index: usize| -> Option<usize> {
            let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
            let (atom, shell0) = (index / per_atom, index % per_atom);
            shells
                .iter()
                .position(|shell| shell.atom_index == atom && shell.shell0 == shell0)
        };
        let mut parameter_directions = extra.to_vec();
        if let Some(path) = self.nn_path() {
            let mut offset = Jet::<D, ORDER, N>::constant(0.0);
            let mut offset_moves = false;
            for (slot, increment) in path.increments::<D, ORDER, N>(dirs.dirs())? {
                if slot.class == crate::nn::path::PARAM_INCREMENT {
                    offset += increment;
                    offset_moves = true;
                    continue;
                }
                let entry = crate::nn::class(slot.class)?;
                if crate::nn::adjoint_jet::slot_is_seeded(self, shells, entry, slot.slot, nat) {
                    parameter_directions.push((slot.class, slot.slot, increment));
                }
            }
            if offset_moves {
                parameters.energy_offset = Some(offset);
            }
            parameters.density_moves = path.density_moves::<D, ORDER, N>(dirs.dirs())?;
        }
        for (d, direction) in dirs.dirs().iter().enumerate() {
            if let Direction::Param { class, index } = direction {
                parameter_directions.push((*class, *index, variables[d]));
            }
        }
        for (class, index, delta) in &parameter_directions {
            if delta.value() != 0.0 {
                return Err(GxtbError::InvalidInput(
                    "parameter Taylor increments must have zero base value".into(),
                ));
            }
            match *class {
                seed::PARAM_CN_COVALENT_RADIUS => {
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: cn_covalent_radius[{index}] with {nat} atoms"
                        )));
                    }
                    // The log direction `r_cov·(1 + t)` (`d/dt = p·d/dp`).
                    rcov_h0[*index] *= Jet::<D, ORDER, N>::constant(1.0) + *delta;
                }
                seed::PARAM_EEQBC_CHI => {
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: eeqbc_chi[{index}] with {nat} atoms"
                        )));
                    }
                    chi_directions.push((*index, *delta));
                }
                seed::PARAM_QVSZP_EXPONENT_SCALE => {
                    let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
                    let (atom, shell0) = (index / per_atom, index % per_atom);
                    let shell_index = shells
                        .iter()
                        .position(|shell| shell.atom_index == atom && shell.shell0 == shell0)
                        .ok_or_else(|| {
                            GxtbError::InvalidInput(format!(
                                "Jet Route-A seed: qvszp_exponent_scale[{index}]: atom {atom} \
                                 carries no shell {shell0} in this basis"
                            ))
                        })?;
                    h0_exponent_scale[shell_index] += *delta;
                    h0_scaled_shell[shell_index] = true;
                }
                seed::PARAM_ACP_PROJECTOR_EXPONENT => {
                    let mut hit = 0usize;
                    for (projector, spec) in self.projectors.specs.iter().enumerate() {
                        if spec.atom_index == *index {
                            acp_exponent_scale[projector] += *delta;
                            hit += 1;
                        }
                    }
                    if hit == 0 {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: acp_projector_exponent[{index}]: atom {index} \
                             carries no ACP projector (no exponent to seed)"
                        )));
                    }
                }
                seed::PARAM_H0_SELFENERGY | seed::PARAM_H0_SELFENERGY_CN => {
                    let shell_index = shell_of_index(*index).ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: {class}[{index}] names no shell in this basis"
                        ))
                    })?;
                    let table = if *class == seed::PARAM_H0_SELFENERGY {
                        &mut parameters.shell_level_shift
                    } else {
                        &mut parameters.shell_level_cn_shift
                    };
                    let entries = table
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(0.0); nshell]);
                    entries[shell_index] += *delta;
                }
                seed::PARAM_SHELL_HUBBARD => {
                    let shell_index = shell_of_index(*index).ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: shell_hubbard[{index}] names no shell in this \
                             basis"
                        ))
                    })?;
                    let entries = parameters
                        .shell_hardness_scale
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(1.0); nshell]);
                    entries[shell_index] += *delta;
                }
                seed::PARAM_FOCK_CSCALE => {
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: fock_cscale[{index}] with {nat} atoms"
                        )));
                    }
                    let entries = parameters
                        .atom_fock_cscale_scale
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(1.0); nat]);
                    entries[*index] += *delta;
                }
                seed::PARAM_AES_DIPOLE_SCALE => {
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: aes_dipole_scale[{index}] with {nat} atoms"
                        )));
                    }
                    // ADDITIVE, so the base is 0 and not 1: the registry
                    // declares `aes_dipole_scale` as
                    // `Parameterization::Additive` ("sign is not fixed"), and
                    // `force_adjoint_jet` hands the column a `dp/dx` chain
                    // that assumes the seed carries THE PARAMETER ITSELF for
                    // an additive class and the log direction only for a
                    // multiplicative one. Seeding this one multiplicatively
                    // (as `fock_cscale` and `hubbard` correctly are) scales
                    // the whole column by `s_A` — measured as exactly
                    // `-0.669722779` on oxygen before this was fixed.
                    let entries = parameters
                        .atom_aes_dipole_scale
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(0.0); nat]);
                    entries[*index] += *delta;
                }
                seed::PARAM_SPIN_SCALE => {
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: spin_scale[{index}] with {nat} atoms"
                        )));
                    }
                    // ADDITIVE, so the base is 0 — the registry's declaration
                    // for this class, read rather than inherited.
                    let entries = parameters
                        .atom_spin_scale
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(0.0); nat]);
                    entries[*index] += *delta;
                }
                "hubbard_derivs" => {
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: hubbard_derivs[{index}] with {nat} atoms"
                        )));
                    }
                    // ADDITIVE on `Γ_A` (the registry's declaration).
                    let entries = gamma3_atom_delta
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(0.0); nat]);
                    entries[*index] += *delta;
                }
                seed::PARAM_TB3_KSHELL => {
                    let width = crate::parameters::G_XTB_MAX_SHELLS;
                    if *index >= width {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: tb3_kshell[{index}] with {width} global slots"
                        )));
                    }
                    // MULTIPLICATIVE on `K_l` (the log increment).
                    let entries = gamma3_kshell_delta
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(0.0); width]);
                    entries[*index] += *delta;
                }
                seed::PARAM_H0_KSHELL => {
                    let width = crate::parameters::G_XTB_MAX_SHELLS;
                    if *index >= width {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: h0_kshell[{index}] with {width} global slots"
                        )));
                    }
                    // MULTIPLICATIVE on every shell's `K_{shell0}` with
                    // `shell0 == index`: one global value, read by all atoms.
                    let entries = parameters
                        .shell_kshell_scale
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(1.0); nshell]);
                    for (s, shell) in shells.iter().enumerate() {
                        if shell.shell0 == *index {
                            entries[s] += *delta;
                        }
                    }
                }
                seed::PARAM_HUBBARD => {
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: hubbard[{index}] with {nat} atoms"
                        )));
                    }
                    let entries = parameters
                        .atom_hubbard_scale
                        .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(1.0); nat]);
                    entries[*index] += *delta;
                }
                seed::PARAM_REPULSION_ALPHA | seed::PARAM_REPULSION_ZEFF => {
                    if *index >= nat {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: {class}[{index}] with {nat} atoms"
                        )));
                    }
                    let table = if *class == seed::PARAM_REPULSION_ALPHA {
                        &mut parameters.atom_repulsion_alpha_scale
                    } else {
                        &mut parameters.atom_repulsion_zeff_scale
                    };
                    let entries =
                        table.get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(1.0); nat]);
                    entries[*index] += *delta;
                }
                other => {
                    return Err(Refused::NotImplemented {
                        feature: format!(
                            "the Route-A parameter direction of class `{other}` (not a class \
                             the seed places: the exponent classes enter the Gaussian \
                             exponents, the χ and covalent-radius classes the descriptor \
                             chains, the shell level / shell hardness / repulsion scales their \
                             own tables; the BOCORR coefficient scale the \
                             exchange kernel; `hubbard`, `aes_dipole_scale` and \
                             `spin_scale` are not placed yet)"
                        ),
                        stage: "the parameter-direction Jet seed (design §1.3)".to_string(),
                    });
                }
            }
        }
        // `γ3_s(t) − γ3_s = δΓ_A·K_l·(1 + δK_l) + Γ_A·K_l·δK_l` with the
        // SHIFTED `Γ_A` and `K_l` the density was converged at: every term
        // has zero base value, and the product keeps the mixed second order.
        if gamma3_atom_delta.is_some() || gamma3_kshell_delta.is_some() {
            let entries = parameters
                .shell_gamma3_shift
                .get_or_insert_with(|| vec![Jet::<D, ORDER, N>::constant(0.0); nshell]);
            let zero = Jet::<D, ORDER, N>::constant(0.0);
            for (s, shell) in shells.iter().enumerate() {
                let atom = shell.atom_index;
                let z = self.molecule.atoms()[atom].atomic_number;
                let gamma = view.hubbard_derivs_atom(z, atom)?;
                let kshell = view.tb3_kshell(shell.shell0)?;
                let d_gamma = gamma3_atom_delta.as_ref().map_or(zero, |d| d[atom]);
                let d_kshell = gamma3_kshell_delta
                    .as_ref()
                    .map_or(zero, |d| d[shell.shell0]);
                entries[s] += d_gamma * kshell * (d_kshell + 1.0) + d_kshell * (gamma * kshell);
            }
        }

        // --- CN^{H0}(t): the general erf count over the seeded geometry ----
        // Molecule: the triangular `j < i` walk of
        // `gxtb_erf_coordination_numbers_with_shifts`. Cell: the ORDERED image
        // walk of `coordination::periodic_coordination_sum` over that
        // function's own image set (`GXTB_ERF_CN_CUTOFF`, the atom pair
        // margin) — the sets are decided on the base `f64` geometry and held
        // fixed (design §1.4(e)), exactly as `jet::first_slice` fixes the CN
        // image set of the repulsion slice.
        let mut cn_h0 = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
        match self.cell.as_ref() {
            None => {
                for i in 0..nat {
                    for j in (i + 1)..nat {
                        let r = route_a_distance(&positions[i], &positions[j]);
                        if r.value() <= 1.0e-12
                            || r.value() > crate::coordination::GXTB_ERF_CN_CUTOFF
                        {
                            continue;
                        }
                        let count = crate::coordination::d4_erf_count_with_radius(
                            r,
                            rcov_h0[i] + rcov_h0[j],
                            crate::coordination::GXTB_ERF_CN_KCN,
                            1.0,
                        );
                        cn_h0[i] += count;
                        cn_h0[j] += count;
                    }
                }
            }
            Some(cell) => {
                let cutoff = crate::coordination::GXTB_ERF_CN_CUTOFF;
                let (images, translations) =
                    self.route_a_images::<D, ORDER, N>(cell, cutoff, seeded_lattice)?;
                for (image, t) in images.iter().zip(translations.iter()) {
                    for i in 0..nat {
                        for j in 0..nat {
                            if image.is_home() && i == j {
                                continue;
                            }
                            let r = seed::pair_distance(&positions[i], &positions[j], t);
                            if r.value() <= 1.0e-12 || r.value() > cutoff {
                                continue;
                            }
                            cn_h0[i] += crate::coordination::d4_erf_count_with_radius(
                                r,
                                rcov_h0[i] + rcov_h0[j],
                                crate::coordination::GXTB_ERF_CN_KCN,
                                1.0,
                            );
                        }
                    }
                }
            }
        }

        // --- CN^{basis}(t) ---------------------------------------------------
        let cn_basis = match self.route_a.basis_cn {
            BasisCnForm::Global => cn_h0.clone(),
            BasisCnForm::MctcErf => {
                let mut rcov = Vec::with_capacity(nat);
                for atom in self.molecule.atoms() {
                    let z = atom.atomic_number;
                    let radius = view.qvszp_cov_radius(z)?;
                    if !(radius.is_finite() && radius > 0.0) {
                        return Err(GxtbError::InvalidInput(format!(
                            "Jet Route-A seed: the q-vSZP MCTC-erf CN covalent radius of Z={z} \
                             must be positive and finite, got {radius}"
                        )));
                    }
                    rcov.push(radius);
                }
                let mut cn = vec![Jet::<D, ORDER, N>::constant(0.0); nat];
                match self.cell.as_ref() {
                    // The MOLECULAR q-vSZP MCTC-erf loop has no cutoff at all
                    // (`qvszp_mctc_erf_coordination_numbers`, the `r <= 1e-12`
                    // guard only); the PERIODIC branch screens at
                    // `QVSZP_BASIS_CN_PERIODIC_CUTOFF`. Both are reproduced,
                    // not unified.
                    None => {
                        for i in 0..nat {
                            for j in (i + 1)..nat {
                                let r = route_a_distance(&positions[i], &positions[j]);
                                if r.value() <= 1.0e-12 {
                                    continue;
                                }
                                // `qvszp_mctc_erf_coordination_count` is this
                                // expression at f64 (the same
                                // `k·(r − rc)/rc^p`, one `erf`).
                                let count = crate::coordination::d4_erf_count(
                                    r,
                                    rcov[i] + rcov[j],
                                    crate::integrals::QVSZP_BASIS_CN_KCN,
                                    crate::integrals::QVSZP_BASIS_CN_NORM_EXP,
                                );
                                cn[i] += count;
                                cn[j] += count;
                            }
                        }
                    }
                    Some(cell) => {
                        let cutoff = crate::integrals::QVSZP_BASIS_CN_PERIODIC_CUTOFF;
                        let (images, translations) =
                            self.route_a_images::<D, ORDER, N>(cell, cutoff, seeded_lattice)?;
                        for (image, t) in images.iter().zip(translations.iter()) {
                            for i in 0..nat {
                                for j in 0..nat {
                                    if image.is_home() && i == j {
                                        continue;
                                    }
                                    let r = seed::pair_distance(&positions[i], &positions[j], t);
                                    if r.value() <= 1.0e-12 || r.value() > cutoff {
                                        continue;
                                    }
                                    cn[i] += crate::coordination::d4_erf_count(
                                        r,
                                        rcov[i] + rcov[j],
                                        crate::integrals::QVSZP_BASIS_CN_KCN,
                                        crate::integrals::QVSZP_BASIS_CN_NORM_EXP,
                                    );
                                }
                            }
                        }
                    }
                }
                cn
            }
            BasisCnForm::Logistic => unreachable!("refused above"),
        };

        // --- q_EEQ(t): the generic EEQ-BC value path chain with the χ directions on the RHS ---------
        let q_eeq =
            self.route_a_charges::<D, ORDER, N>(positions, seeded_lattice, &chi_directions)?;

        // --- the contraction coefficients from the value kernels -------------
        let mut coefficients = Vec::with_capacity(nshell);
        for (shell_index, shell) in shells.iter().enumerate() {
            let atom = shell.atom_index;
            coefficients.push(self.shell_coefficients(
                &view,
                shell_index,
                q_eeq[atom],
                cn_basis[atom],
                h0_scaled_shell[shell_index].then_some(h0_exponent_scale[shell_index]),
            )?);
        }

        Ok(SeededGeometry {
            positions: seeded.positions,
            lattice: seeded.lattice,
            cell: self.cell.clone(),
            images: self.images.clone(),
            cn_basis,
            cn_h0,
            q_eeq,
            coefficients,
            h0_exponent_scale,
            acp_exponent_scale,
            driver_order: ORDER,
            parameters,
            field: field_jet::<D, ORDER, N>(dirs),
        })
    }

    /// The contraction coefficients of shell `shell_index` from its atom's
    /// EEQ-BC basis charge `q` and basis coordination number `cn` (the Route-A
    /// value kernels): the raw q-vSZP basis over its constant metric, and the
    /// H0 basis with the scaled response factors over the H0-exponent metric —
    /// the Jet metric of the exponents scaled by `h0_scale` when the shell's
    /// `qvszp_exponent_scale` moves, the constant one otherwise.
    ///
    /// Route A calls it once per shell on the seeded descriptors; the local
    /// second-order adjoints of the NN-xTB path Hessian
    /// (`response::strain_frozen::path_hessian`) call it on local Jet
    /// variables, so both differentiate the same expression.
    pub(crate) fn shell_coefficients<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        view: &crate::parameters::GxtbParameterView<'_>,
        shell_index: usize,
        q: Jet<D, ORDER, N>,
        cn: Jet<D, ORDER, N>,
        h0_scale: Option<Jet<D, ORDER, N>>,
    ) -> Result<ShellCoefficients<Jet<D, ORDER, N>>> {
        let shell = &self.shells()[shell_index];
        let z = shell.atomic_number;
        let (exponents, c0, c1) =
            crate::integrals::qvszp_primitive_tables(view, z, shell.shell0, shell.exponents.len())?;
        if exponents
            .iter()
            .zip(shell.exponents.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(GxtbError::InvalidInput(format!(
                "Jet Route-A seed: the primitive table of Z={z} shell {} is not the \
                 basis's (the seed's shells are not the state's shells)",
                shell.shell0
            )));
        }
        let base_k0 = view.qvszp_p_k0(z)?;
        let k1 = view.qvszp_p_k1(z)?;
        let base_k2 = view.qvszp_p_k2(z)?;
        let base_k3 = view.qvszp_p_k3(z)?;
        let scaling = view.qvszp_scaling(z)?;
        let scaled = (
            base_k0 * scaling.k0,
            base_k2 * scaling.k2,
            base_k3 * scaling.k3,
        );
        let (k0, k2, k3) = if self.route_a.use_h0_scaled_qvszp_basis_response {
            scaled
        } else {
            (base_k0, base_k2, base_k3)
        };
        // The raw basis: a constant metric (its exponents never move).
        let metric =
            crate::integrals::primitive_metric(&exponents, shell.angular_momentum, shell.center)?;
        let q_eff = crate::formula::qvszp::qvszp_qeff_value(q, cn, k0, k1, k2, k3);
        let raw_chain = crate::formula::qvszp::qvszp_raw_coefficients(q_eff, &c0, &c1);
        let raw = crate::formula::qvszp::normalize_with_metric(&raw_chain, &metric)?;
        // The H0 basis: the scaled response factors; a constant metric
        // unless an exponent direction scales this shell (then the Jet
        // metric of the scaled exponents, as `seed` does).
        let q_eff_h0 =
            crate::formula::qvszp::qvszp_qeff_value(q, cn, scaled.0, k1, scaled.1, scaled.2);
        let raw_h0_chain = crate::formula::qvszp::qvszp_raw_coefficients(q_eff_h0, &c0, &c1);
        let h0 = match h0_scale {
            Some(scale) => {
                let h0_exponents: Vec<Jet<D, ORDER, N>> = shell
                    .h0_exponents
                    .iter()
                    .map(|exponent| Jet::<D, ORDER, N>::constant(*exponent) * scale)
                    .collect();
                let h0_metric =
                    primitive_metric_jet(&h0_exponents, shell.angular_momentum, shell.center)?;
                crate::formula::qvszp::normalize_with_jet_metric(&raw_h0_chain, &h0_metric)?
            }
            None => {
                let h0_metric = crate::integrals::primitive_metric(
                    &shell.h0_exponents,
                    shell.angular_momentum,
                    shell.center,
                )?;
                crate::formula::qvszp::normalize_with_metric(&raw_h0_chain, &h0_metric)?
            }
        };
        Ok(ShellCoefficients { raw, h0 })
    }

    /// One descriptor image set of the periodic Route-A seed: the production
    /// enumeration `lattice_translations_within(cell, cutoff, pair_margin)` —
    /// the SAME call `coordination::periodic_coordination_sum` makes for
    /// whichever CN this is — together with the Jet translations
    /// `T = n·A(t)` of those images (constant under a Cartesian seed, moving
    /// under a strain one).
    ///
    /// The SET is fixed on the base `f64` cell (design §1.4(e)), so the fold is
    /// the exact derivative of "the descriptor as production computes it".
    fn route_a_images<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        cell: &Lattice,
        cutoff: f64,
        lattice: Option<&[[Jet<D, ORDER, N>; 3]; 3]>,
    ) -> Result<(Vec<LatticeImage>, Vec<[Jet<D, ORDER, N>; 3]>)> {
        let images = lattice_translations_within(
            cell,
            cutoff,
            crate::periodic::pair_margin(cell, self.molecule.atoms()),
        )?;
        let translations = images
            .iter()
            .map(|image| lattice_translation(lattice, image.n))
            .collect::<Result<Vec<_>>>()?;
        Ok((images, translations))
    }

    /// The EEQ-BC basis charges as Jets over the seeded positions (the design notes
    /// §1.4(c)): the generic CN / local-charge pass, the generic augmented
    /// KKT assembly, the production value solution, and the order-by-order
    /// linear solve. Each `(atom, t)` in `chi_directions` adds the Jet
    /// variable `t` to that atom's electronegativity through the right-hand
    /// side — affine in χ, so the exact difference of two assemblies.
    ///
    /// On a cell the assembly is the Γ-FOLDED one
    /// (`formula::eeqbc::assemble_periodic_eeqbc_system`, the single owner of
    /// the folding convention that `fold_periodic_eeqbc` and both production
    /// derivative builders share) over the image set of
    /// `eeqbc_periodic_images`, with the translations Jet-valued so a strain
    /// seed deforms them; the value solution is the production periodic
    /// `eeqbc2025_solve` (which dispatches to `fold_periodic_eeqbc`), copied
    /// into the degree-0 coefficients verbatim by `JetLinearSolve`.
    fn route_a_charges<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        positions: &[[Jet<D, ORDER, N>; 3]],
        lattice: Option<&[[Jet<D, ORDER, N>; 3]; 3]>,
        chi_directions: &[(usize, Jet<D, ORDER, N>)],
    ) -> Result<Vec<Jet<D, ORDER, N>>> {
        use crate::formula::eeqbc::{
            assemble_eeqbc_system, assemble_periodic_eeqbc_system, eeqbc_cn_qloc,
            eeqbc_periodic_images, periodic_eeqbc_cn_qloc,
        };
        type Input = crate::formula::Eeqbc2025Input;

        let nat = positions.len();
        let input = crate::integrals::eeqbc2025_basis_input_with_shifts(
            &self.parameters,
            &self.molecule,
            self.shift_view(),
        )?;
        let periodic: Option<(Vec<LatticeImage>, Vec<[Jet<D, ORDER, N>; 3]>)> =
            match self.cell.as_ref() {
                None => None,
                Some(_) => {
                    let images = eeqbc_periodic_images(&input)?;
                    let translations = images
                        .iter()
                        .map(|image| lattice_translation(lattice, image.n))
                        .collect::<Result<Vec<_>>>()?;
                    Some((images, translations))
                }
            };
        // `cn` / `qloc` do not read χ, so recomputing them for a shifted input
        // returns the same numbers bit for bit; one closure therefore serves
        // the base assembly and every χ direction, molecular or folded.
        let assemble = |input: &Input| -> (Vec<Vec<Jet<D, ORDER, N>>>, Vec<Jet<D, ORDER, N>>) {
            match &periodic {
                Some((images, translations)) => {
                    let (cn, qloc) = periodic_eeqbc_cn_qloc::<Jet<D, ORDER, N>>(
                        input,
                        positions,
                        images,
                        translations,
                    );
                    assemble_periodic_eeqbc_system::<Jet<D, ORDER, N>>(
                        input,
                        positions,
                        images,
                        translations,
                        &cn,
                        &qloc,
                    )
                }
                None => {
                    let (cn, qloc) = eeqbc_cn_qloc::<Jet<D, ORDER, N>>(input, positions);
                    assemble_eeqbc_system::<Jet<D, ORDER, N>>(input, positions, &cn, &qloc)
                }
            }
        };
        let (amat, mut xvec) = assemble(&input);
        let base_xvec = xvec.clone();
        for (atom, direction) in chi_directions {
            let mut shifted = input.clone();
            shifted.chi[*atom] += 1.0;
            let (_, x_plus) = assemble(&shifted);
            for ((x, xp), &base) in xvec.iter_mut().zip(x_plus).zip(&base_xvec) {
                *x += (xp - base) * *direction;
            }
        }
        let solution = crate::formula::eeqbc::eeqbc2025_solve(&input)?;
        let mut q0 = solution.charges;
        q0.push(solution.lagrange_multiplier);
        let augmented = crate::jet::linear::JetLinearSolve::solve(&amat, &xvec, &q0)?;
        Ok(augmented[..nat].to_vec())
    }

    /// Whether `atom` carries at least one ACP projector (an
    /// `acp_projector_exponent` slot of an atom without one has nothing to
    /// seed and is an exact zero for every consumer).
    pub fn atom_has_acp_projector(&self, atom: usize) -> bool {
        self.projectors
            .specs
            .iter()
            .any(|spec| spec.atom_index == atom)
    }

    /// How the installed shifts move with the structure, when they follow it.
    fn nn_path(&self) -> Option<&std::sync::Arc<crate::nn::NnPath>> {
        self.nn_shifts.as_ref().and_then(|shifts| shifts.path())
    }

    /// Whether some direction of `dirs` moves parameters along with the
    /// structure.
    fn follows_geometry(&self, dirs: &JetDirections) -> bool {
        self.nn_path().is_some() && dirs.moves_geometry()
    }

    /// The NN shift view of the options the seed was built with.
    fn shift_view(&self) -> crate::nn::ShiftView<'_> {
        match self.nn_shifts.as_deref() {
            Some(shifts) => crate::nn::ShiftView::new(shifts),
            None => crate::nn::ShiftView::none(),
        }
    }

    /// `x_i(t) = x_i⁰ + Σ_d t_d g_{d,i} + ½ Σ_{d,e} t_d t_e h_{de,i}` for one
    /// per-atom driver.
    ///
    /// The first-order coefficient is the `[nat][3N]` Cartesian table
    /// contracted with the leg's `3N` tangent, or `Σ_αβ ε^d_αβ (∂x_i/∂ε_αβ)`
    /// from the `[nat]` strain table; the second-order one is the
    /// `[nat][3N][3N]` Cartesian table contracted with two tangents, or
    /// `Σ_αβγδ ε^d_αβ ε^e_γδ (∂²x_i/∂ε_αβ ∂ε_γδ)` from the `[nat]` SECOND
    /// strain table (parameter-direction frozen-Fock derivatives).
    ///
    /// A MIXED direction set takes the third branch (mixed strain-displacement descriptor derivatives): its
    /// `(R, R)` pairs read the Cartesian second table, its `(ε, ε)` pairs the
    /// strain second table, and its `(R, ε)` pairs the CROSS table
    /// `∂²x/∂R_{kγ} ∂ε_{αβ}` — `[nat][3N][3][3]`, in the
    /// [`MixedDerivativeFrame::PostStrainCartesian`](crate::response::strain_frame::MixedDerivativeFrame)
    /// frame the seed itself is written in. Without a cross table such a set
    /// stays `driver_order = 1` and both exits refuse `|α| = 2` rather than
    /// dropping the cross term silently.
    #[allow(clippy::too_many_arguments)]
    fn seed_driver<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        values: &[f64],
        first: &[Vec<f64>],
        second: &[Vec<Vec<f64>>],
        strain_table: Option<&[[[f64; 3]; 3]]>,
        strain_second_table: Option<&[StrainSecondDerivative]>,
        strain_cross_table: Option<&[Vec<[[f64; 3]; 3]>]>,
        legs: &[DescriptorLeg],
        variables: &[Jet<D, ORDER, N>; D],
        param_table: fn(&ParamDescriptorTables) -> &[f64],
    ) -> Result<Vec<Jet<D, ORDER, N>>> {
        let all_cartesian = legs
            .iter()
            .all(|leg| matches!(leg, DescriptorLeg::Cartesian(_)));
        let all_strain = legs
            .iter()
            .all(|leg| matches!(leg, DescriptorLeg::Strain(_)));
        values
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                let mut jet = Jet::<D, ORDER, N>::constant(value);
                for (d, leg) in legs.iter().enumerate() {
                    let g = match leg {
                        DescriptorLeg::Cartesian(tangent) => dot(&first[i], tangent),
                        DescriptorLeg::Param(tables) => param_table(tables)[i],
                        DescriptorLeg::Strain(strain) => {
                            let table = strain_table.ok_or_else(|| {
                                GxtbError::InvalidInput(
                                    "Jet overlap seed: a strain leg without a strain table"
                                        .to_string(),
                                )
                            })?;
                            let mut g = 0.0;
                            for alpha in 0..3 {
                                for beta in 0..3 {
                                    g += strain[alpha][beta] * table[i][alpha][beta];
                                }
                            }
                            g
                        }
                    };
                    jet += variables[d] * g;
                }
                if ORDER >= 2 && all_cartesian {
                    for (d, leg_d) in legs.iter().enumerate() {
                        let DescriptorLeg::Cartesian(tangent_d) = leg_d else {
                            continue;
                        };
                        for (e, leg_e) in legs.iter().enumerate().skip(d) {
                            let DescriptorLeg::Cartesian(tangent_e) = leg_e else {
                                continue;
                            };
                            let h = bilinear(&second[i], tangent_d, tangent_e);
                            // ½ Σ_{d,e} h_de t_d t_e = ½ Σ_d h_dd t_d²
                            //                        + Σ_{d<e} h_de t_d t_e
                            let weight = if d == e { 0.5 } else { 1.0 };
                            jet += variables[d] * variables[e] * (weight * h);
                        }
                    }
                }
                if ORDER >= 2 && all_strain {
                    let table = strain_second_table.ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "Jet overlap seed: an order-2 strain leg without a second strain table"
                                .to_string(),
                        )
                    })?;
                    for (d, leg_d) in legs.iter().enumerate() {
                        let DescriptorLeg::Strain(strain_d) = leg_d else {
                            continue;
                        };
                        for (e, leg_e) in legs.iter().enumerate().skip(d) {
                            let DescriptorLeg::Strain(strain_e) = leg_e else {
                                continue;
                            };
                            let mut h = 0.0;
                            for alpha in 0..3 {
                                for beta in 0..3 {
                                    for gamma in 0..3 {
                                        for delta in 0..3 {
                                            h += strain_d[alpha][beta]
                                                * strain_e[gamma][delta]
                                                * table[i][alpha][beta][gamma][delta];
                                        }
                                    }
                                }
                            }
                            let weight = if d == e { 0.5 } else { 1.0 };
                            jet += variables[d] * variables[e] * (weight * h);
                        }
                    }
                }
                if ORDER >= 2
                    && !all_cartesian
                    && !all_strain
                    && let Some(cross) = strain_cross_table
                {
                    // MIXED (R, ε) set: all three pair kinds in ONE pass over
                    // d ≤ e, so the accumulation order is the same shape as
                    // the two pure branches above.
                    let strain_second = strain_second_table.ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "Jet overlap seed: a mixed order-2 set without a second strain table"
                                .to_string(),
                        )
                    })?;
                    for (d, leg_d) in legs.iter().enumerate() {
                        for (e, leg_e) in legs.iter().enumerate().skip(d) {
                            let h = match (leg_d, leg_e) {
                                // A parameter leg carries no second table and
                                // caps `driver_order` at 1; it can only reach
                                // this branch through a cross table, which
                                // exists on a cell only — where a parameter
                                // seed is refused before the legs are built.
                                // Typed, never a silent 0.0.
                                (DescriptorLeg::Param(_), _) | (_, DescriptorLeg::Param(_)) => {
                                    return Err(GxtbError::InvalidInput(
                                        "Jet overlap seed: a parameter leg in an order-2 mixed \
                                         (R, ε) set (no second-order parameter table exists)"
                                            .to_string(),
                                    ));
                                }
                                (
                                    DescriptorLeg::Cartesian(tangent_d),
                                    DescriptorLeg::Cartesian(tangent_e),
                                ) => bilinear(&second[i], tangent_d, tangent_e),
                                (
                                    DescriptorLeg::Strain(strain_d),
                                    DescriptorLeg::Strain(strain_e),
                                ) => {
                                    let mut h = 0.0;
                                    for alpha in 0..3 {
                                        for beta in 0..3 {
                                            for gamma in 0..3 {
                                                for delta in 0..3 {
                                                    h += strain_d[alpha][beta]
                                                        * strain_e[gamma][delta]
                                                        * strain_second[i][alpha][beta][gamma]
                                                            [delta];
                                                }
                                            }
                                        }
                                    }
                                    h
                                }
                                (
                                    DescriptorLeg::Cartesian(tangent),
                                    DescriptorLeg::Strain(strain),
                                )
                                | (
                                    DescriptorLeg::Strain(strain),
                                    DescriptorLeg::Cartesian(tangent),
                                ) => {
                                    // No `t == 0.0` sparsity skip (design §1.2):
                                    // a Cartesian tangent is mostly zeros, but
                                    // skipping would turn `−0.0 + 0.0` into
                                    // `+0.0` and the saving is 27 flops.
                                    let mut h = 0.0;
                                    for (dof, &t) in tangent.iter().enumerate() {
                                        let block = &cross[i][dof];
                                        for alpha in 0..3 {
                                            for beta in 0..3 {
                                                h += t * strain[alpha][beta] * block[alpha][beta];
                                            }
                                        }
                                    }
                                    h
                                }
                            };
                            let weight = if d == e { 0.5 } else { 1.0 };
                            jet += variables[d] * variables[e] * (weight * h);
                        }
                    }
                }
                Ok(jet)
            })
            .collect()
    }
}

impl StrainDrivers {
    /// The production first-order strain tables on a cell — the SAME
    /// foundations `calculator::periodic_stress` builds, in the same form,
    /// so a strain seed and the virial cannot disagree about which CN /
    /// charge response is meant. Radii and electronegativities are those of
    /// the state, with the shifts of an installed NN model.
    fn build(
        parameters: &ParameterStore,
        molecule: &Molecule,
        cell: &Lattice,
        options: &GeneratedScfOptions,
    ) -> Result<Self> {
        use crate::coordination::{
            GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_count, d4_erf_count_radial_derivative,
            periodic_coordination_strain_derivatives,
        };
        use crate::integrals::{
            QVSZP_BASIS_CN_PERIODIC_CUTOFF, eeqbc2025_basis_input_with_shifts,
            qvszp_mctc_erf_coordination_count, qvszp_mctc_erf_coordination_radial_derivative,
        };
        let shifts = options.nn_shift_view();
        let view = parameters.gxtb_with_shifts(shifts);
        let nat = molecule.len();
        let mut rcov_gxtb = Vec::with_capacity(nat);
        let mut rcov_qvszp = Vec::with_capacity(nat);
        for (index, atom) in molecule.atoms().iter().enumerate() {
            let z = atom.atomic_number;
            rcov_gxtb.push(view.cn_rcov_for_atom(z, index)?);
            rcov_qvszp.push(view.qvszp_cov_radius(z)?);
        }
        let cn_h0 = periodic_coordination_strain_derivatives(
            cell,
            molecule,
            GXTB_ERF_CN_CUTOFF,
            |i, j, r| {
                let rc = rcov_gxtb[i] + rcov_gxtb[j];
                (
                    d4_erf_count(r, rc, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                )
            },
        )?;
        let cn_basis = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
            Some(periodic_coordination_strain_derivatives(
                cell,
                molecule,
                QVSZP_BASIS_CN_PERIODIC_CUTOFF,
                |i, j, r| {
                    let rc = rcov_qvszp[i] + rcov_qvszp[j];
                    (
                        qvszp_mctc_erf_coordination_count(r, rc),
                        qvszp_mctc_erf_coordination_radial_derivative(r, rc),
                    )
                },
            )?)
        } else if options.use_global_coordination_for_qvszp_basis_cn {
            Some(cn_h0.clone())
        } else {
            None
        };
        let basis_input = eeqbc2025_basis_input_with_shifts(parameters, molecule, shifts)?;
        let q = crate::formula::eeqbc2025_charge_strain_derivatives_periodic(&basis_input)?;
        Ok(Self {
            q,
            cn_basis,
            cn_h0,
            second_inputs: StrainSecondInputs {
                molecule: molecule.clone(),
                cell: cell.clone(),
                rcov_gxtb,
                rcov_qvszp,
                use_mctc_erf_basis_cn: options.use_mctc_erf_coordination_for_qvszp_basis_cn,
                use_global_basis_cn: options.use_global_coordination_for_qvszp_basis_cn,
                eeqbc: basis_input,
            },
            second: std::sync::OnceLock::new(),
            cross: std::sync::OnceLock::new(),
        })
    }

    /// The order-2 strain tables (parameter-direction frozen-Fock derivatives), built on FIRST USE — only a
    /// seed that asks for `|α| = 2` on an all-strain direction set needs them.
    ///
    /// # Errors
    /// Any failure of the two producers (a non-finite cutoff, a failing image
    /// enumeration, a singular EEQ-BC `A_0`).
    fn second(&self) -> Result<&StrainSecondTables> {
        if let Some(tables) = self.second.get() {
            return Ok(tables);
        }
        let built = self.build_second()?;
        let _ = self.second.set(built);
        Ok(self.second.get().expect("just set"))
    }

    fn build_second(&self) -> Result<StrainSecondTables> {
        use crate::coordination::{
            GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_count_radial_derivative,
            d4_erf_count_radial_second_derivative, periodic_coordination_strain_second_derivatives,
        };
        use crate::integrals::{
            QVSZP_BASIS_CN_PERIODIC_CUTOFF, qvszp_mctc_erf_coordination_radial_derivative,
            qvszp_mctc_erf_coordination_radial_second_derivative,
        };
        let inputs = &self.second_inputs;
        let cn_h0 = periodic_coordination_strain_second_derivatives(
            &inputs.cell,
            &inputs.molecule,
            GXTB_ERF_CN_CUTOFF,
            |i, j, r| {
                let rc = inputs.rcov_gxtb[i] + inputs.rcov_gxtb[j];
                (
                    d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_second_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                )
            },
        )?;
        let cn_basis = if inputs.use_mctc_erf_basis_cn {
            Some(periodic_coordination_strain_second_derivatives(
                &inputs.cell,
                &inputs.molecule,
                QVSZP_BASIS_CN_PERIODIC_CUTOFF,
                |i, j, r| {
                    let rc = inputs.rcov_qvszp[i] + inputs.rcov_qvszp[j];
                    (
                        qvszp_mctc_erf_coordination_radial_derivative(r, rc),
                        qvszp_mctc_erf_coordination_radial_second_derivative(r, rc),
                    )
                },
            )?)
        } else if inputs.use_global_basis_cn {
            Some(cn_h0.clone())
        } else {
            None
        };
        let q = crate::formula::eeqbc2025_charge_strain_second_derivatives_periodic(&inputs.eeqbc)?;
        Ok(StrainSecondTables { q, cn_basis, cn_h0 })
    }

    /// The MIXED `(R, ε)` cross tables (mixed strain-displacement descriptor derivatives), built on FIRST USE —
    /// only a seed that asks for `|α| = 2` on a direction set carrying BOTH
    /// kinds of leg needs them, and their EEQ-BC half costs `3·nat` Jet
    /// assemblies.
    ///
    /// # Errors
    /// Any failure of the two producers (a non-finite cutoff, a failing image
    /// enumeration, a singular EEQ-BC `A_0`).
    fn cross(&self) -> Result<&StrainCrossTables> {
        if let Some(tables) = self.cross.get() {
            return Ok(tables);
        }
        let built = self.build_cross()?;
        let _ = self.cross.set(built);
        Ok(self.cross.get().expect("just set"))
    }

    fn build_cross(&self) -> Result<StrainCrossTables> {
        use crate::coordination::{
            GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_count_radial_derivative,
            d4_erf_count_radial_second_derivative, periodic_coordination_mixed_strain_derivatives,
        };
        use crate::integrals::{
            QVSZP_BASIS_CN_PERIODIC_CUTOFF, qvszp_mctc_erf_coordination_radial_derivative,
            qvszp_mctc_erf_coordination_radial_second_derivative,
        };
        let inputs = &self.second_inputs;
        let cn_h0 = periodic_coordination_mixed_strain_derivatives(
            &inputs.cell,
            &inputs.molecule,
            GXTB_ERF_CN_CUTOFF,
            |i, j, r| {
                let rc = inputs.rcov_gxtb[i] + inputs.rcov_gxtb[j];
                (
                    d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_second_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                )
            },
        )?;
        let cn_basis = if inputs.use_mctc_erf_basis_cn {
            Some(periodic_coordination_mixed_strain_derivatives(
                &inputs.cell,
                &inputs.molecule,
                QVSZP_BASIS_CN_PERIODIC_CUTOFF,
                |i, j, r| {
                    let rc = inputs.rcov_qvszp[i] + inputs.rcov_qvszp[j];
                    (
                        qvszp_mctc_erf_coordination_radial_derivative(r, rc),
                        qvszp_mctc_erf_coordination_radial_second_derivative(r, rc),
                    )
                },
            )?)
        } else if inputs.use_global_basis_cn {
            Some(cn_h0.clone())
        } else {
            None
        };
        let q = crate::formula::eeqbc2025_charge_mixed_strain_derivatives_periodic(&inputs.eeqbc)?;
        Ok(StrainCrossTables { q, cn_basis, cn_h0 })
    }
}

/// `c(q, CN)` to second order around the base point, composed with the seeded
/// driver DISPLACEMENTS `dq`, `dcn` (both of which have value zero).
///
/// Exact through second order; the third- and fourth-order coefficients of
/// the composition are missing, which is what
/// [`SeededGeometry::driver_order`] records and the exits enforce.
fn compose_coefficients<const D: usize, const ORDER: usize, const N: usize>(
    coeff: &[f64],
    dcoeff_dq: &[f64],
    dcoeff_dcn: &[f64],
    second: Option<&crate::formula::qvszp::QvszpCoefficientSecondResponse>,
    dq: Jet<D, ORDER, N>,
    dcn: Jet<D, ORDER, N>,
) -> Vec<Jet<D, ORDER, N>> {
    let dq2 = dq * dq;
    let dqdcn = dq * dcn;
    let dcn2 = dcn * dcn;
    coeff
        .iter()
        .enumerate()
        .map(|(p, &c)| {
            let mut jet = Jet::<D, ORDER, N>::constant(c);
            jet += dq * dcoeff_dq[p];
            jet += dcn * dcoeff_dcn[p];
            if let Some(second) = second {
                jet += dq2 * (0.5 * second.d2coeff_dq2[p]);
                jet += dqdcn * second.d2coeff_dqdcn[p];
                jet += dcn2 * (0.5 * second.d2coeff_dcn2[p]);
            }
            jet
        })
        .collect()
}

/// `Σ_a x_a y_a`.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y.iter()).map(|(a, b)| a * b).sum()
}

/// `Σ_ab m_ab x_a y_b`.
fn bilinear(m: &[Vec<f64>], x: &[f64], y: &[f64]) -> f64 {
    m.iter()
        .zip(x.iter())
        .map(|(row, xa)| xa * dot(row, y))
        .sum()
}

/// The q-vSZP BASIS coordination numbers (values AND geometry derivatives),
/// with the same option-driven form selection `RawOverlapHessianContext::build`
/// uses.
///
/// The selection matters: the default is the MCTC-erf CN, and two option flags
/// switch it. Picking a different form here — or in a caller that wants the
/// matching `dCN/dR` table to chain-rule the `dcoeff/dCN` leg with — silently
/// drives the basis with a different descriptor, which is a ~1e-1 relative
/// error in the first derivative and not a subtle one.
pub(crate) fn basis_coordination(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<crate::coordination::CoordinationResult> {
    if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        crate::integrals::qvszp_mctc_erf_coordination_numbers(parameters, molecule)
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)
    } else {
        crate::integrals::qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )
    }
}

#[cfg(test)]
mod tests;
