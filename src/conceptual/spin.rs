// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite-temperature conceptual-DFT descriptors's SPIN channel (design §16.2, theory §18): property-list items 57's
//! spin half, 65 the spin chemical potential, 66 the spin hardness and 67 the
//! charge–spin coupling.
//!
//! # The variables, stated first because there are two conventions
//!
//! `N = N_α + N_β` and **`M = N_α − N_β`** — NOT `M/2`, and not `S_z`. A
//! source that writes the spin variable as `S_z = (N_α − N_β)/2` reports a
//! `μ_S` twice this one and second derivatives four times this one, and no sum
//! rule anywhere would notice the difference. Theory §18.1.
//!
//! ```text
//!     μ_N = ∂A/∂N |_M = (μ_α + μ_β)/2                              (51 in the (N,M) frame)
//!     μ_S = ∂A/∂M |_N = (μ_α − μ_β)/2                              (65)
//!     η_NN = ∂²A/∂N²|_M ,  η_SS = ∂²A/∂M²|_N (66) ,  η_NS = ∂²A/∂N∂M (67)
//! ```
//!
//! with `μ_σ = ∂A/∂N_σ` the chemical potential of ONE spin channel, which for
//! a Fermi-smeared reference is literally that channel's own Fermi level
//! ([`crate::hessian::metallic::UnrestrictedSmearedState`] carries one per
//! spin, under two separate particle-number constraints).
//!
//! # Item 67 is a Maxwell relation, and it is built twice
//!
//! `∂/∂N(∂A/∂M)` and `∂/∂M(∂A/∂N)` agree if and only if the per-spin Hessian
//! `H_στ = ∂μ_σ/∂N_τ` is symmetric (theory (18.8)). This module therefore runs
//! TWO independent solves — a charge perturbation `δN = (½, ½)` read for
//! `δμ_S`, and a spin perturbation `δN = (½, −½)` read for `δμ_N` — and
//! MEASURES their difference ([`SpinConceptualIdentities::maxwell_residual`]).
//! `H` is never symmetrised.
//!
//! # Why the kernel is here at all
//!
//! With frozen orbitals the two channels fill independently, `H` is diagonal,
//! and `η_SS = η_NN` IDENTICALLY (theory (18.10)): the spin hardness would be
//! a charge hardness wearing a spin label, which is exactly what this module's
//! predecessor deferral warned against. Everything that separates them lives
//! in the off-diagonal of `H`, i.e. in the coupled UHF kernel — design §16.2's
//! "the same objects in the triplet channel of §9.1, whose kernel already
//! exists". The independent-particle numbers are still RETURNED
//! ([`SpinGlobalDescriptors::independent_particle_hardness`]) so the coupled
//! ones have a known-wrong sibling to be separated from, and so the shipped
//! [`super::grand_canonical`] charge route stays reproducible from this
//! report.
//!
//! # The three routes are the charge module's three routes
//!
//! 1. [`spin_grand_canonical_descriptors`] — analytic, `kT > 0`, the 2×2
//!    constrained occupation response of theory §18.4. [`Provenance::Analytic`].
//! 2. [`spin_finite_difference_descriptors`] — seven converged SCFs on the
//!    integer `(N, M)` lattice. A FINITE DIFFERENCE by definition, so
//!    [`Provenance::FiniteDifference`], exactly as the charge route is.
//! 3. [`spin_frozen_orbital_descriptors`] — the `kT → 0` limit, per-spin
//!    frontier pairs. At `kT = 0` the free energy has a KINK and not a
//!    curvature, so every second-order quantity here is an explicit unit-step
//!    difference with the step written down (theory §18.8).
//!
//! # What a closed-shell fixture proves here: nothing
//!
//! On a restricted reference the two channels are the same matrices, so
//! `μ_S = 0`, `η_NS = 0` and the two mixed Fukui vectors vanish IDENTICALLY.
//! Every gate in this file runs on an open shell and asserts
//! [`SpinConceptualReport::open_shell`] first.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::hessian::metallic::MolecularSmearedState;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;
use crate::response::solver::FERMI_DOS_FLOOR;

use super::{AtomPartition, refuse_periodic, scf_convergence, weighted_band_density};

/// Largest deviation the four spin sum rules of theory (18.20)–(18.23) may
/// show before the report warns and sets `converged = false`.
///
/// The four sums are `1, 0, 0, 1` EXACTLY in the SCF's own metric, because
/// `Σ_A q_A^{(σn)} = [(C^σ)ᵀ S C^σ]_nn = 1` and the two constraints (18.14)
/// fix `Σ_n δf^σ_n` outright. Nothing is normalised: a route that divided by
/// its own sum would report the required value whatever it computed.
///
/// **Measured (tightened SCF, release profile).** Water cation
/// doublet: route 1 at `kT = 6.3336e-2 Eh` `3.886e-16`, route 2 (SIX distinct
/// SCFs in six charge-dependent q-vSZP bases — the `M − 2` corner of a doublet
/// IS the reference, by `A(M) = A(−M)`) `5.551e-16`, route 3 `3.331e-16`. CH₃
/// radical, route 1: `7.425e-16`. Debug profile lands within a factor of two
/// of each (`2.359e-16` / `9.992e-16` / …); the spread between the two
/// profiles is itself the size of the effect being bounded.
///
/// `1e-10` leaves six decades over the worst of them while still catching a
/// normalisation at the `1e-8` level — the same reasoning and the same number
/// as the charge module's [`super::FUKUI_SUM_RULE_TOLERANCE`], which it
/// deliberately mirrors.
pub const SPIN_FUKUI_SUM_RULE_TOLERANCE: f64 = 1.0e-10;

/// Largest `|∂μ_S/∂N − ∂μ_N/∂M|` (Eh) the Maxwell relation of theory (18.8)
/// may show before the report warns.
///
/// The two are equal iff the per-spin Hessian is symmetric, which is the
/// coupled kernel's own symmetry `G_{(σn),(τm)} = G_{(τm),(σn)}` carried
/// through a 2×2 inverse. `G` is built column by column from separate kernel
/// applications, so the residual measures a real property of the assembly, not
/// an arithmetic rearrangement.
///
/// **Measured (`kT = 6.3336e-2 Eh`, release profile):** water
/// cation `8.882e-16 Eh` on an `η_NS` of `5.219e0`; CH₃ radical `2.220e-16` on
/// `1.064e0`. The per-spin Hessian's own asymmetry `|H_αβ − H_βα|` is
/// `9.437e-16` and `1.110e-16`, and `G`'s is `4.441e-16` in both — the
/// residual is that asymmetry travelling through a 2×2 inverse and nothing
/// else. `1e-9` is a rounding bound on quantities of order `1e0 Eh` propagated
/// through a dense solve of dimension `2·nao`, seven decades over the worst
/// measurement; a genuine transposition in the `G` assembly moves `η_NS` by
/// `O(H_αβ) = 4.5e-1`, eleven decades away.
pub const SPIN_MAXWELL_TOLERANCE: f64 = 1.0e-9;

/// Bands whose `Θ^σ_n` falls below this FRACTION of the channel's largest
/// `Θ` contribute no COLUMN to the kernel matrix `G` of theory (18.15).
///
/// This is exact where `Θ = 0` (the band's own row of (18.19) then gives
/// `δf = 0` with no division at all) and an `O(Θ)` truncation elsewhere; the
/// dropped weight is REPORTED as
/// [`SpinOccupationDiagnostics::kernel_dropped_weight`] rather than assumed
/// negligible. `Θ` spans ~180 decades on a gapped molecule (theory §17's water
/// measurement), so the saving is the difference between `2·nao` kernel
/// applications and a handful.
///
/// `1e-14` is one decade under `ε_mach/(2·nao)` at `nao ≈ 30`: a dropped band
/// cannot move a sum of order `D_σ` by more than rounding.
pub const KERNEL_BAND_WEIGHT_FLOOR: f64 = 1.0e-14;

/// Smallest `|η_SS|` (Eh) at which the spin softness `S_SS = 1/η_SS` is
/// reported. Below it the quotient is WITHHELD and a warning names the
/// measured `η_SS`, exactly as [`super::HARDNESS_FLOOR`] does for the charge
/// channel — and it is the same number, because the two hardnesses live on the
/// same scale (theory (18.10) makes them equal at the independent-particle
/// level).
pub const SPIN_HARDNESS_FLOOR: f64 = super::HARDNESS_FLOOR;

/// Largest `max_σ |Σ_n f^σ_n − N_σ|` the rebuilt reference may show before the
/// grand-canonical spin route warns.
///
/// This is a reporting guard for the absolute particle counts. The Fermi
/// solver also resolves the minority populations relative to their scale in
/// a gapped channel. The response constraints independently fix `δN_σ`
/// through `S` and `H`.
pub const REFERENCE_FILLING_TOLERANCE: f64 = 1.0e-7;

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Whether the occupation response of theory §18.4 carries the coupled kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinKernelCoupling {
    /// (18.15) with `G` built from
    /// `crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply` — the
    /// production setting.
    SelfConsistent,
    /// **FALSIFIER SWITCH (theory §18.3).** `G ≡ 0`, so `H = diag(1/D_α, 1/D_β)`
    /// and `η_SS = η_NN` identically.
    ///
    /// This returns descriptors that are KNOWN-WRONG for a coupled system, on
    /// purpose, so a gate can show the production numbers MOVE. The structural
    /// identities (the sum rules, the Maxwell relation) do NOT move — the
    /// kernel-free problem is still a consistent variational one — so their
    /// survival is not evidence, which is the whole point.
    IndependentParticle,
}

/// What the grand-canonical spin route measured about its occupation channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpinOccupationDiagnostics {
    /// The electronic temperature (Eh) the descriptors belong to.
    pub electronic_kt: f64,
    /// `D_α = Σ_n Θ^α_n` (1/Eh) at `f_max = 1`.
    pub dos_alpha: f64,
    /// `D_β`.
    pub dos_beta: f64,
    /// How many kernel applications built `G` (one per retained band column).
    pub kernel_columns: usize,
    /// `Σ_{dropped} Θ / (D_α + D_β)` — the weight
    /// [`KERNEL_BAND_WEIGHT_FLOOR`] discarded, measured.
    pub kernel_dropped_weight: f64,
    /// `max |G|` (Eh) — the SCALE of the coupling, so a gate can say the
    /// kernel is resolvable before asserting anything it changed.
    pub kernel_max_abs: f64,
    /// `max |G − Gᵀ|` (Eh) over the RETAINED block. Built asymmetrically —
    /// every column from its own kernel application, every row from its own MO
    /// projection — measured, never imposed.
    ///
    /// Restricted to the retained block on purpose: a band dropped by
    /// [`KERNEL_BAND_WEIGHT_FLOOR`] contributes a zero COLUMN against a
    /// generally nonzero row, and counting that pair would report the
    /// truncation (whose size is [`Self::kernel_dropped_weight`]) as an
    /// assembly error.
    pub kernel_asymmetry: f64,
    /// `S_στ = ∂N_σ/∂μ_τ` of (18.17), row-major `[[S_αα, S_αβ], [S_βα, S_ββ]]`.
    pub susceptance: [[f64; 2]; 2],
    /// `H = S⁻¹` of (18.18), the per-spin Hessian `∂²A/∂N_σ∂N_τ`.
    pub hessian: [[f64; 2]; 2],
    /// Smallest pivot magnitude in the dense solve of (18.19), relative to the
    /// largest. A conditioning MEASUREMENT, not a tolerance.
    pub min_pivot: f64,
    /// `max_σ |Σ_n f^σ_n − N_σ|` — the reference filling AGAINST the electron
    /// counts it was built from.
    ///
    /// Measured rather than assumed: `Θ` and `μ_σ` come from re-diagonalising
    /// the converged spin Fock and refilling with the SCF's OWN filler, and
    /// this is the number that says the refill reproduced the state instead of
    /// describing a different one. Every constraint of theory (18.14) is
    /// written against `N_σ`, so a defect here would move every descriptor.
    pub reference_filling_defect: f64,
    /// Partially occupied bands in the α channel
    /// ([`MolecularSmearedState::partial`]).
    pub partial_bands_alpha: usize,
    /// The same for β.
    pub partial_bands_beta: usize,
    /// Whether the kernel was on.
    pub coupling: SpinKernelCoupling,
}

/// WHICH derivative produced a [`SpinConceptualReport`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpinConceptualRoute {
    /// Route 1 (theory §18.4): analytic, at the SCF's own electronic
    /// temperature.
    GrandCanonical(SpinOccupationDiagnostics),
    /// Route 2 (theory §18.7): the integer `(N, M)` lattice.
    FiniteDifference {
        /// The step in `M` used for `μ_S` and `η_SS` (always `2.0`: `N` and
        /// `M` share parity, so `ΔM = ±1` at fixed `N` does not exist).
        spin_step: f64,
        /// The step in `N` of the mixed stencil (always `1.0`).
        charge_step: f64,
        /// How many DISTINCT SCFs ran (corners that coincide by the spin
        /// symmetry `A(M) = A(−M)` are run once).
        probes: usize,
    },
    /// Route 3 (theory §18.8): per-spin frontier pairs, `kT → 0`.
    FrozenOrbital {
        /// `ε^α_LUMO − ε^α_HOMO` (Eh).
        alpha_gap: f64,
        /// `ε^β_LUMO − ε^β_HOMO` (Eh).
        beta_gap: f64,
    },
}

impl SpinConceptualRoute {
    /// A short label for reports and warnings.
    pub fn label(&self) -> &'static str {
        match self {
            Self::GrandCanonical(_) => "grand-canonical spin channel (finite temperature)",
            Self::FiniteDifference { .. } => "finite difference on the integer (N, M) lattice",
            Self::FrozenOrbital { .. } => "frozen-orbital spin channel (Koopmans, kT to 0)",
        }
    }

    /// `true` for the one route that is an APPROXIMATION to another route
    /// here rather than a derivative in its own right.
    pub fn approximates_finite_difference(&self) -> bool {
        matches!(self, Self::FrozenOrbital { .. })
    }
}

/// Which route [`spin_conceptual_report`] should take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinConceptualRouteRequest {
    /// Route 1 (needs `kT > 0`).
    GrandCanonical(SpinKernelCoupling),
    /// Route 2 (runs up to seven SCFs).
    FiniteDifference,
    /// Route 3.
    FrozenOrbital,
}

/// Items 51 (in the `(N, M)` frame), 65, 66 and 67.
///
/// ATOMIC UNITS: every chemical potential and hardness in Hartree, every
/// softness in `1/Eh`. `M = N_α − N_β` throughout (module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpinGlobalDescriptors {
    /// `μ_α = ∂A/∂N_α` (Eh).
    pub chemical_potential_alpha: f64,
    /// `μ_β`.
    pub chemical_potential_beta: f64,
    /// `μ_N = (μ_α + μ_β)/2` (Eh) — item 51 read in the `(N, M)` frame.
    pub chemical_potential: f64,
    /// Item 65: `μ_S = (μ_α − μ_β)/2` (Eh). Identically zero on a closed shell.
    pub spin_chemical_potential: f64,
    /// `η_NN = ∂²A/∂N²|_M` (Eh).
    ///
    /// `None` on route 2, where the integer lattice has no `ΔN` step at fixed
    /// `M` (theory §18.7's last bullet) — reported as ABSENT rather than as
    /// the `η_NN + η_SS` combination the four-corner stencil would give.
    ///
    /// **This is NOT `ConceptualDftReport::hardness`.** The charge module's
    /// Parr–Pearson `η` differences GROUND-state ions, so `M` follows `N` and
    /// that number is `∂²A/∂N_α²`. The two agree on a closed shell and differ
    /// on an open one (theory §18.10 item 2).
    pub hardness: Option<f64>,
    /// Item 66: `η_SS = ∂²A/∂M²|_N` (Eh).
    pub spin_hardness: Option<f64>,
    /// Item 67: `η_NS`, built as `∂μ_S/∂N` (theory (18.8a)).
    pub charge_spin_coupling: Option<f64>,
    /// Item 67 again, built as `∂μ_N/∂M` from a SEPARATE solve (18.8b). The
    /// two are the Maxwell relation and their difference is
    /// [`SpinConceptualIdentities::maxwell_residual`].
    pub charge_spin_coupling_transpose: Option<f64>,
    /// `S_SS = 1/η_SS` (1/Eh). `None` when `|η_SS| < `[`SPIN_HARDNESS_FLOOR`].
    pub spin_softness: Option<f64>,
    /// Route 1 only: `η_NN` of theory (18.10), i.e. with the kernel switched
    /// off. Carried so the coupled number has its known-wrong sibling beside
    /// it and so [`super::grand_canonical`]'s `η = 1/D_F` is reproducible.
    pub independent_particle_hardness: Option<f64>,
    /// Route 1 only: `η_SS` of (18.10). Equal to
    /// [`Self::independent_particle_hardness`] by construction — that equality
    /// is the degeneracy the coupled numbers have to break.
    pub independent_particle_spin_hardness: Option<f64>,
}

/// The MEASURED `Σ_A` of each condensed vector.
///
/// Every entry is a measurement. No route normalises.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpinFukuiSumRules {
    /// `Σ_A ∂ρ_A/∂N`, which must be `1`.
    pub charge_from_charge: f64,
    /// `Σ_A ∂m_A/∂N`, which must be `0`.
    pub spin_from_charge: f64,
    /// `Σ_A ∂ρ_A/∂M`, which must be `0`.
    pub charge_from_spin: f64,
    /// `Σ_A ∂m_A/∂M`, which must be `1`.
    pub spin_from_spin: f64,
}

impl SpinFukuiSumRules {
    /// The worst deviation from the value each sum is required to take.
    pub fn worst_deviation(&self) -> f64 {
        (self.charge_from_charge - 1.0)
            .abs()
            .max(self.spin_from_charge.abs())
            .max(self.charge_from_spin.abs())
            .max((self.spin_from_spin - 1.0).abs())
    }
}

/// Item 57's spin half: the four condensed first derivatives of theory
/// (18.20)–(18.23).
///
/// One entry per atom, in the molecule's own order, all DIMENSIONLESS.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinCondensedFukui {
    /// `∂ρ_A/∂N |_M` — the charge Fukui function in the `(N, M)` frame.
    pub charge_fukui: Vec<f64>,
    /// **Item 57 (spin)**: `∂m_A/∂N |_M`, the SPIN Fukui function — how the
    /// local magnetization responds to adding charge.
    pub spin_fukui: Vec<f64>,
    /// `∂ρ_A/∂M |_N` — how the local charge responds to adding spin. A
    /// DIFFERENT object from [`Self::spin_fukui`]: the two are conjugate to
    /// different fields and there is no Maxwell relation between them (theory
    /// §18.5). They coincide only in the independent-particle limit.
    pub charge_response_to_spin: Vec<f64>,
    /// `∂m_A/∂M |_N` — the magnetization Fukui function.
    pub magnetization_fukui: Vec<f64>,
    /// `s^S_A = S_SS · ∂m_A/∂M` (1/Eh). `None` when the spin softness is.
    pub local_spin_softness: Option<Vec<f64>>,
    /// The MEASURED sum rules.
    pub sum_rules: SpinFukuiSumRules,
}

impl SpinCondensedFukui {
    /// Number of atoms.
    pub fn atom_count(&self) -> usize {
        self.charge_fukui.len()
    }

    /// `max_A |∂m_A/∂N|` — the SCALE of the spin Fukui function. A gate that
    /// asserts anything about item 57 must first assert this is resolvable, or
    /// a closed-shell zero vector would satisfy it.
    pub fn spin_fukui_scale(&self) -> f64 {
        self.spin_fukui.iter().fold(0.0_f64, |a, v| a.max(v.abs()))
    }

    /// `max_A |∂ρ_A/∂M|`, under the same rule.
    pub fn charge_response_scale(&self) -> f64 {
        self.charge_response_to_spin
            .iter()
            .fold(0.0_f64, |a, v| a.max(v.abs()))
    }

    /// `max_A |∂m_A/∂M − ∂ρ_A/∂N|` — the independent-particle degeneracy of
    /// theory §18.5, MEASURED. Zero at that level; nonzero exactly to the
    /// extent the coupled kernel is doing something.
    pub fn independent_particle_degeneracy(&self) -> f64 {
        self.magnetization_fukui
            .iter()
            .zip(self.charge_fukui.iter())
            .fold(0.0_f64, |a, (m, c)| a.max((m - c).abs()))
    }

    /// `max_A |∂m_A/∂N − ∂ρ_A/∂M|` — the OTHER degeneracy of §18.5. Also a
    /// measurement, and NOT an identity to assert away from the
    /// independent-particle limit.
    pub fn mixed_degeneracy(&self) -> f64 {
        self.spin_fukui
            .iter()
            .zip(self.charge_response_to_spin.iter())
            .fold(0.0_f64, |a, (s, c)| a.max((s - c).abs()))
    }

    /// `max_A − min_A` over [`Self::magnetization_fukui`] — a vector summing
    /// to one is satisfied by a uniform `1/N_at`, so the spread is what says
    /// the descriptor distinguishes sites at all.
    pub fn magnetization_spread(&self) -> f64 {
        let max = self
            .magnetization_fukui
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let min = self
            .magnetization_fukui
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b));
        if self.magnetization_fukui.is_empty() {
            0.0
        } else {
            max - min
        }
    }
}

/// The MEASURED residuals of the relations between the numbers this module
/// returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpinConceptualIdentities {
    /// `|∂μ_S/∂N − ∂μ_N/∂M|` (Eh) — the Maxwell relation of theory (18.8),
    /// from two separate solves. `0` where the route forms only one of them.
    pub maxwell_residual: f64,
    /// `max |G − Gᵀ|` (Eh) on route 1; `0` elsewhere.
    pub kernel_asymmetry: f64,
    /// `|H_αβ − H_βα|` (Eh) — the same statement one level up.
    pub hessian_asymmetry: f64,
    /// `max_{solve, σ} |Σ_n δf^σ_n − δN_σ|` — theory (18.14)'s TWO constraints,
    /// measured on the solved occupation change BEFORE any condensation.
    ///
    /// This is what isolates the linear algebra: `Σ_n δf^σ_n = Σ_τ S_στ δμ_τ`
    /// and `δμ = H δN`, so the constraint closes only when `H` really is
    /// `S⁻¹`. The sum rules of [`SpinFukuiSumRules`] pin the SUM and the
    /// DIFFERENCE of the same two numbers but AFTER the Mulliken
    /// condensation, so a nonzero value here with clean sum rules would mean
    /// the two errors cancelled in the partition — which is why both are
    /// reported.
    ///
    /// `0` on the routes that solve no linear system (2 and 3).
    pub constraint_residual: f64,
    /// `|S_SS · η_SS − 1|`, or `0` when the softness was withheld.
    pub spin_softness_reciprocal: f64,
    /// [`SpinFukuiSumRules::worst_deviation`].
    pub fukui_sum_worst: f64,
}

impl SpinConceptualIdentities {
    /// The worst of the EXACT identities — not including the sum rule, which
    /// has its own bound ([`SPIN_FUKUI_SUM_RULE_TOLERANCE`]).
    pub fn worst_exact(&self) -> f64 {
        self.constraint_residual.max(self.spin_softness_reciprocal)
    }
}

/// Finite-temperature conceptual-DFT descriptors's spin channel: everything one route computed, with the route it came
/// from.
#[derive(Clone, Debug)]
pub struct SpinConceptualReport {
    /// WHICH derivative these numbers are. Read this first.
    pub route: SpinConceptualRoute,
    /// Items 51 (`(N, M)` frame), 65, 66, 67.
    pub global: SpinGlobalDescriptors,
    /// Item 57's spin half.
    pub condensed: SpinCondensedFukui,
    /// The measured identity residuals.
    pub identities: SpinConceptualIdentities,
    /// `N` of the reference state.
    pub electron_count: f64,
    /// `M = N_α − N_β` of the reference state.
    pub magnetization: f64,
    /// `true` when `M ≠ 0` OR the reference is unrestricted. Every spin
    /// descriptor here is identically zero when this is `false`, so a gate
    /// asserting anything about them must assert this first.
    pub open_shell: bool,
    /// `true` when every SCF and solve behind the report succeeded AND every
    /// exact identity and the sum rules landed inside their bounds.
    pub converged: bool,
    /// [`Provenance::Analytic`] for routes 1 and 3 on a converged state,
    /// [`Provenance::FiniteDifference`] for route 2 (by definition), and
    /// [`Provenance::Unconverged`] whenever something behind the report did
    /// not converge. `converged = false` with `Provenance::Analytic` is
    /// unrepresentable (design §2.2).
    pub provenance: Provenance,
    /// Non-fatal observations, from the RETURNED measurements above.
    pub warnings: Vec<String>,
}

impl SpinConceptualReport {
    /// Number of atoms the condensed descriptors run over.
    pub fn atom_count(&self) -> usize {
        self.condensed.atom_count()
    }
}

// ---------------------------------------------------------------------------
// The single entry point
// ---------------------------------------------------------------------------

/// Finite-temperature conceptual-DFT descriptors's spin channel: run `route` on `molecule` and return its descriptors.
///
/// ```no_run
/// use gxtb_rs::conceptual::spin::{
///     SPIN_FUKUI_SUM_RULE_TOLERANCE, SpinConceptualRouteRequest, spin_conceptual_report,
/// };
/// use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
///
/// let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
/// let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)?;
/// // The spin channel is identically zero on a closed shell: use the cation.
/// let cation = Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2)?;
/// let report = spin_conceptual_report(
///     &calculator,
///     &cation,
///     &GeneratedScfOptions::default(),
///     SpinConceptualRouteRequest::FrozenOrbital,
/// )?;
/// assert!(report.open_shell);
/// // MEASURED, never imposed.
/// assert!(report.condensed.sum_rules.worst_deviation() < SPIN_FUKUI_SUM_RULE_TOLERANCE);
/// # Ok::<(), gxtb_rs::GxtbError>(())
/// ```
///
/// # Errors
/// Whatever the chosen route refuses — see each route's own documentation.
pub fn spin_conceptual_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    route: SpinConceptualRouteRequest,
) -> Result<SpinConceptualReport> {
    let options = &crate::nn::path::fitted(options, molecule)?;
    match route {
        SpinConceptualRouteRequest::FiniteDifference => {
            spin_finite_difference_descriptors(calculator, molecule, options)
        }
        SpinConceptualRouteRequest::GrandCanonical(coupling) => {
            let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
            spin_grand_canonical_descriptors_with(&mut generated, options, coupling)
        }
        SpinConceptualRouteRequest::FrozenOrbital => {
            let generated = calculator.generate_scf_state(molecule, options.clone())?;
            spin_frozen_orbital_descriptors(&generated, options)
        }
    }
}

// ---------------------------------------------------------------------------
// Route 1: the grand-canonical (finite-temperature) spin descriptors
// ---------------------------------------------------------------------------

/// Route 1 with the production coupling (theory §18.4).
///
/// # Errors
/// See [`spin_grand_canonical_descriptors_with`].
pub fn spin_grand_canonical_descriptors(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<SpinConceptualReport> {
    spin_grand_canonical_descriptors_with(generated, options, SpinKernelCoupling::SelfConsistent)
}

/// Route 1, with the kernel-coupling switch exposed.
///
/// `options` must be the options `generated` was produced with: the electronic
/// temperature is read from them, and evaluating `Θ` at a different `kT` than
/// the SCF filled at would describe a different state while looking identical.
///
/// # Errors
/// * [`GxtbError::NotImplemented`] with finite-temperature conceptual-DFT descriptors for a PERIODIC state
///   (`refuse_periodic`).
/// * [`GxtbError::InvalidInput`] when `kT = 0` (the integer path has no
///   `∂N_σ/∂μ_σ`; use [`spin_frozen_orbital_descriptors`]), when the state
///   carries no Fock/overlap/electron counts, when a restricted state has an
///   odd electron count, when either channel's `D_σ` is at or below
///   [`FERMI_DOS_FLOOR`], and when the dense solve of (18.19) is singular.
pub fn spin_grand_canonical_descriptors_with(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    coupling: SpinKernelCoupling,
) -> Result<SpinConceptualReport> {
    refuse_periodic(
        &generated.scc_potential.molecule,
        "grand-canonical spin-channel",
    )?;

    let kt = options.resolved_electronic_kt();
    if !(kt.is_finite() && kt > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the grand-canonical spin-channel conceptual descriptors need a strictly positive \
             electronic temperature, got kT = {kt} Eh. At kT = 0 the filling is integer, both \
             D_sigma = dN_sigma/dmu_sigma vanish and the free energy has a KINK rather than a \
             curvature (theory 18.8); the frozen-orbital spin route and the finite-difference \
             spin route are the two that are defined there"
        )));
    }

    let reference = SpinReferenceState::from_state(generated, kt)?;
    let electrons = (reference.electrons[0] + reference.electrons[1]) as f64;
    let magnetization = reference.electrons[0] as f64 - reference.electrons[1] as f64;
    let open_shell = reference.unrestricted || magnetization != 0.0;

    for (channel, label) in ["alpha", "beta"].into_iter().enumerate() {
        let dos = reference.dos[channel];
        if !(dos > FERMI_DOS_FLOOR) {
            return Err(refuse_vanishing_channel_dos(
                channel, label, dos, kt, &reference,
            ));
        }
    }

    let system = SpinOccupationSystem::build(generated, options, &reference, kt, coupling)?;

    // TWO SEPARATE SOLVES, deliberately: the charge one is read for `mu_S` and
    // the spin one for `mu_N`, and their agreement is the Maxwell relation of
    // theory (18.8). Nothing is copied between them.
    let charge = system.response(&reference, [0.5, 0.5]);
    let spin = system.response(&reference, [0.5, -0.5]);

    let hessian = system.hessian;
    let eta_nn = 0.25 * (hessian[0][0] + hessian[0][1] + hessian[1][0] + hessian[1][1]);
    let eta_ss = 0.25 * (hessian[0][0] - hessian[0][1] - hessian[1][0] + hessian[1][1]);
    // (18.8a) from the CHARGE solve, (18.8b) from the SPIN solve.
    let eta_ns_from_charge = 0.5 * (charge.delta_mu[0] - charge.delta_mu[1]);
    let eta_ns_from_spin = 0.5 * (spin.delta_mu[0] + spin.delta_mu[1]);

    // (18.10): the same algebra with G switched off, for the report to carry
    // its own known-wrong sibling.
    let ip_hardness = 0.25 * (1.0 / reference.dos[0] + 1.0 / reference.dos[1]);

    let partition = AtomPartition::from_state(generated)?;
    let charge_condensed = SpinOccupationSystem::condense(&reference, &partition, &charge)?;
    let spin_condensed = SpinOccupationSystem::condense(&reference, &partition, &spin)?;

    let (converged, residual, iterations) = scf_convergence(generated);
    let mut warnings = Vec::new();
    if !converged {
        warnings.push(format!(
            "the SCF behind the grand-canonical spin descriptors did not converge (residual \
             {residual:.3e} after {iterations} cycles); mu_alpha and mu_beta are the Fermi \
             levels of the LAST iterate, not of a stationary state"
        ));
    }
    if !open_shell {
        warnings.push(
            "the reference state is CLOSED SHELL: mu_S, eta_NS and the two mixed condensed \
             vectors are identically zero here, and nothing in this report distinguishes a \
             correct spin channel from a broken one (theory 18.5)"
                .to_string(),
        );
    }
    if system.diagnostics.reference_filling_defect > REFERENCE_FILLING_TOLERANCE {
        warnings.push(format!(
            "the thermal occupations on the converged spin spectra miss the target particle \
             numbers by {:.3e}; the spin occupation response requires the specified N_sigma",
            system.diagnostics.reference_filling_defect
        ));
    }
    if system.diagnostics.kernel_dropped_weight > 1.0e-10 {
        warnings.push(format!(
            "the kernel band floor {KERNEL_BAND_WEIGHT_FLOOR:.1e} discarded {:.3e} of the total \
             Theta weight; the coupled hardness carries that truncation",
            system.diagnostics.kernel_dropped_weight
        ));
    }

    finish(SpinRouteOutput {
        route: SpinConceptualRoute::GrandCanonical(system.diagnostics),
        chemical_potential_alpha: reference.mu[0],
        chemical_potential_beta: reference.mu[1],
        hardness: Some(eta_nn),
        spin_hardness: Some(eta_ss),
        charge_spin_coupling: Some(eta_ns_from_charge),
        charge_spin_coupling_transpose: Some(eta_ns_from_spin),
        independent_particle_hardness: Some(ip_hardness),
        independent_particle_spin_hardness: Some(ip_hardness),
        charge_fukui: charge_condensed.charge,
        spin_fukui: charge_condensed.spin,
        charge_response_to_spin: spin_condensed.charge,
        magnetization_fukui: spin_condensed.spin,
        kernel_asymmetry: system.diagnostics.kernel_asymmetry,
        hessian_asymmetry: (hessian[0][1] - hessian[1][0]).abs(),
        constraint_residual: charge
            .constraint_residual([0.5, 0.5])
            .max(spin.constraint_residual([0.5, -0.5])),
        electron_count: electrons,
        magnetization,
        open_shell,
        converged,
        provenance: Provenance::from_convergence(converged, residual, iterations),
        warnings,
    })
}

/// Refuse a channel with no Fermi surface, naming the measurement and the two
/// routes that DO work there.
///
/// [`GxtbError::InvalidInput`] and not a deferral (design §15(h2)): it is a
/// statement about the REFERENCE STATE, and both alternative routes in this
/// module produce descriptors for exactly that state — mirroring
/// [`super::grand_canonical`]'s own refusal.
fn refuse_vanishing_channel_dos(
    channel: usize,
    label: &str,
    dos: f64,
    kt: f64,
    reference: &SpinReferenceState,
) -> GxtbError {
    let mu = reference.mu[channel];
    let occupied = reference.energies[channel]
        .iter()
        .filter(|&&eps| eps < mu)
        .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let empty = reference.energies[channel]
        .iter()
        .filter(|&&eps| eps > mu)
        .fold(f64::INFINITY, |a, &b| a.min(b));
    let gap = empty - occupied;
    GxtbError::InvalidInput(format!(
        "grand-canonical spin-channel descriptors: D_{label} = {dos:.6e} 1/Eh is at or below the \
         Fermi-DOS floor {FERMI_DOS_FLOOR:.1e}. The {label} channel is GAPPED at this \
         temperature (mu = {mu:.6} Eh, kT = {kt:.4e} Eh, frontier gap {gap:.6} Eh = {:.1} kT), so \
         every entry of H = S^-1 diverges while the numerator of each Fukui vector vanishes on \
         the same scale (theory 17.4). Raise the electronic temperature, or use the \
         frozen-orbital or the finite-difference spin route, which are defined here",
        gap / kt
    ))
}

/// The converged spectrum and fixed-particle Fermi reference for each spin.
struct SpinReferenceState {
    /// `C^σ` (AO × MO) per channel.
    coefficients: [Matrix; 2],
    /// `ε^σ_n`.
    energies: [Vec<f64>; 2],
    /// `Θ^σ_n = −∂f/∂ε` at `f_max = 1`.
    theta: [Vec<f64>; 2],
    /// The fixed-particle occupations of the converged spectrum, in `[0, 1]`.
    occupations: [Vec<f64>; 2],
    /// `D_σ = Σ_n Θ^σ_n`.
    dos: [f64; 2],
    /// `μ_σ`, the channel's own Fermi level.
    mu: [f64; 2],
    /// `N_σ`.
    electrons: [usize; 2],
    /// Base densities the kernel is linearised at (`P/2, P/2` for restricted).
    base: [Matrix; 2],
    /// Partially occupied bands per channel.
    partial: [usize; 2],
    /// Whether the SCF itself was unrestricted.
    unrestricted: bool,
}

impl SpinReferenceState {
    fn from_state(generated: &GeneratedScfState, kt: f64) -> Result<Self> {
        let state = &generated.electronic_state;
        let overlap = state.overlap.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "spin conceptual descriptors: the state carries no overlap".to_string(),
            )
        })?;
        let (alpha_fock, beta_fock, alpha_electrons, beta_electrons, base, unrestricted) =
            if let Some(alpha_density) = state.alpha_density.as_ref() {
                let beta_density = state.beta_density.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "spin conceptual descriptors: the unrestricted state carries no beta \
                         density"
                            .to_string(),
                    )
                })?;
                (
                    state
                        .alpha_fock
                        .as_ref()
                        .ok_or_else(|| missing("alpha Fock"))?
                        .clone(),
                    state
                        .beta_fock
                        .as_ref()
                        .ok_or_else(|| missing("beta Fock"))?
                        .clone(),
                    state
                        .alpha_electron_count
                        .ok_or_else(|| missing("alpha electron count"))?,
                    state
                        .beta_electron_count
                        .ok_or_else(|| missing("beta electron count"))?,
                    [alpha_density.clone(), beta_density.clone()],
                    true,
                )
            } else {
                let fock = state.fock.as_ref().ok_or_else(|| missing("Fock"))?.clone();
                let density = state
                    .density
                    .as_ref()
                    .ok_or_else(|| missing("converged density"))?;
                let electrons = state
                    .electron_count
                    .ok_or_else(|| missing("electron count"))?;
                if !electrons.is_multiple_of(2) {
                    return Err(GxtbError::InvalidInput(format!(
                        "spin conceptual descriptors: a RESTRICTED state with {electrons} \
                         electrons cannot be split into equal spin channels; the open-shell \
                         descriptors need the UNRESTRICTED state"
                    )));
                }
                let half = density.scaled(0.5);
                (
                    fock.clone(),
                    fock,
                    electrons / 2,
                    electrons / 2,
                    [half.clone(), half],
                    false,
                )
            };

        let alpha =
            MolecularSmearedState::from_exact_filling(&alpha_fock, overlap, alpha_electrons, 1.0, kt)?;
        let beta =
            MolecularSmearedState::from_exact_filling(&beta_fock, overlap, beta_electrons, 1.0, kt)?;

        let theta = |channel: &MolecularSmearedState| -> Vec<f64> {
            let smearing = channel.smearing();
            channel
                .energies()
                .iter()
                .map(|&eps| smearing.diagonal_ratio(eps))
                .collect()
        };
        let theta_alpha = theta(&alpha);
        let theta_beta = theta(&beta);
        Ok(Self {
            dos: [theta_alpha.iter().sum(), theta_beta.iter().sum()],
            mu: [
                alpha.smearing().fermi_level(),
                beta.smearing().fermi_level(),
            ],
            energies: [alpha.energies().to_vec(), beta.energies().to_vec()],
            occupations: [alpha.occupations().to_vec(), beta.occupations().to_vec()],
            theta: [theta_alpha, theta_beta],
            partial: [alpha.partial().len(), beta.partial().len()],
            coefficients: [alpha.coefficients().clone(), beta.coefficients().clone()],
            electrons: [alpha_electrons, beta_electrons],
            base,
            unrestricted,
        })
    }

    /// Number of bands (identical in both channels: one basis, one overlap).
    fn bands(&self) -> usize {
        self.energies[0].len()
    }
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "the spin conceptual descriptors require the {what} on the converged state"
    ))
}

/// The linear system of theory (18.19), its dense factorisation and the 2×2
/// susceptance/Hessian pair it produces.
struct SpinOccupationSystem {
    /// `x^τ` of (18.16), one per channel, over the composite index
    /// `idx(σ, n) = σ·bands + n`.
    response_vectors: [Vec<f64>; 2],
    /// `H = S⁻¹`.
    hessian: [[f64; 2]; 2],
    /// Everything a caller or a gate needs to read about the solve.
    diagnostics: SpinOccupationDiagnostics,
}

/// One solved perturbation: the occupation change and the two multipliers.
struct SpinOccupationResponse {
    delta_f: Vec<f64>,
    delta_mu: [f64; 2],
}

impl SpinOccupationResponse {
    /// `max_σ |Σ_n δf^σ_n − δN_σ|` — theory (18.14), MEASURED on the solved
    /// occupation change rather than assumed from the algebra that produced
    /// it. It closes only when `H` really inverts `S`.
    fn constraint_residual(&self, delta_n: [f64; 2]) -> f64 {
        let bands = self.delta_f.len() / 2;
        (0..2)
            .map(|spin| {
                (self.delta_f[spin * bands..(spin + 1) * bands]
                    .iter()
                    .sum::<f64>()
                    - delta_n[spin])
                    .abs()
            })
            .fold(0.0_f64, f64::max)
    }
}

/// The condensed pair a response produces.
struct CondensedPair {
    charge: Vec<f64>,
    spin: Vec<f64>,
}

impl SpinOccupationSystem {
    fn build(
        generated: &mut GeneratedScfState,
        options: &GeneratedScfOptions,
        reference: &SpinReferenceState,
        kt: f64,
        coupling: SpinKernelCoupling,
    ) -> Result<Self> {
        let bands = reference.bands();
        let dimension = 2 * bands;
        let mut kernel = vec![vec![0.0_f64; dimension]; dimension];
        // Which composite slots got a COLUMN. A dropped column is a zero
        // column against a generally nonzero row, so the symmetry measurement
        // below has to be restricted to the kept block or it would report the
        // truncation as an assembly error.
        let mut kept = vec![false; dimension];
        let mut columns = 0usize;
        let mut dropped = 0.0_f64;

        if coupling == SpinKernelCoupling::SelfConsistent {
            let scale = reference.theta[0]
                .iter()
                .chain(reference.theta[1].iter())
                .fold(0.0_f64, |a, &b| a.max(b));
            let floor = KERNEL_BAND_WEIGHT_FLOOR * scale;
            let nao = reference.coefficients[0].nrows();
            for source_spin in 0..2 {
                for source_band in 0..bands {
                    if !(reference.theta[source_spin][source_band] > floor) {
                        dropped += reference.theta[source_spin][source_band];
                        continue;
                    }
                    // The rank-one AO density |tau m><tau m| in channel `tau`,
                    // the other channel exactly zero.
                    let mut density = [Matrix::zeros(nao, nao), Matrix::zeros(nao, nao)];
                    let target = &mut density[source_spin];
                    for row in 0..nao {
                        let left = reference.coefficients[source_spin][(row, source_band)];
                        if left == 0.0 {
                            continue;
                        }
                        for column in 0..nao {
                            target[(row, column)] =
                                left * reference.coefficients[source_spin][(column, source_band)];
                        }
                    }
                    let (image_alpha, image_beta) = {
                        let state = &generated.electronic_state;
                        let potential = &mut generated.scc_potential;
                        ucphf_analytic_kernel_apply(
                            state,
                            potential,
                            options,
                            &reference.base[0],
                            &reference.base[1],
                            &density[0],
                            &density[1],
                        )?
                    };
                    columns += 1;
                    let images = [image_alpha, image_beta];
                    let column_index = source_spin * bands + source_band;
                    kept[column_index] = true;
                    for probe_spin in 0..2 {
                        let coefficients = &reference.coefficients[probe_spin];
                        let image = &images[probe_spin];
                        for probe_band in 0..bands {
                            kernel[probe_spin * bands + probe_band][column_index] =
                                sandwich(image, coefficients, probe_band);
                        }
                    }
                }
            }
        }

        let total_weight = reference.dos[0] + reference.dos[1];
        let mut kernel_max = 0.0_f64;
        let mut kernel_asymmetry = 0.0_f64;
        for row in 0..dimension {
            for column in 0..dimension {
                kernel_max = kernel_max.max(kernel[row][column].abs());
                if kept[row] && kept[column] {
                    kernel_asymmetry =
                        kernel_asymmetry.max((kernel[row][column] - kernel[column][row]).abs());
                }
            }
        }

        // (18.19): `(I + Theta G) x = Theta 1_tau`, well scaled because Theta
        // spans ~180 decades and Theta^-1 is never formed.
        let mut operator = vec![vec![0.0_f64; dimension]; dimension];
        for spin in 0..2 {
            for band in 0..bands {
                let row = spin * bands + band;
                let weight = reference.theta[spin][band];
                for column in 0..dimension {
                    operator[row][column] = weight * kernel[row][column];
                }
                operator[row][row] += 1.0;
            }
        }
        let mut rhs = [vec![0.0_f64; dimension], vec![0.0_f64; dimension]];
        for (channel, vector) in rhs.iter_mut().enumerate() {
            for band in 0..bands {
                vector[channel * bands + band] = reference.theta[channel][band];
            }
        }
        let min_pivot = solve_dense(operator, &mut rhs)?;

        // S_{sigma tau} = sum over the sigma block of x^tau  (18.17).
        let mut susceptance = [[0.0_f64; 2]; 2];
        for (channel, vector) in rhs.iter().enumerate() {
            for spin in 0..2 {
                susceptance[spin][channel] =
                    vector[spin * bands..(spin + 1) * bands].iter().sum::<f64>();
            }
        }
        let hessian = invert_two_by_two(&susceptance)?;

        let [alpha_vector, beta_vector] = rhs;
        Ok(Self {
            response_vectors: [alpha_vector, beta_vector],
            hessian,
            diagnostics: SpinOccupationDiagnostics {
                electronic_kt: kt,
                dos_alpha: reference.dos[0],
                dos_beta: reference.dos[1],
                kernel_columns: columns,
                kernel_dropped_weight: if total_weight > 0.0 {
                    dropped / total_weight
                } else {
                    0.0
                },
                kernel_max_abs: kernel_max,
                kernel_asymmetry,
                susceptance,
                hessian,
                min_pivot,
                reference_filling_defect: (0..2)
                    .map(|spin| {
                        (reference.occupations[spin].iter().sum::<f64>()
                            - reference.electrons[spin] as f64)
                            .abs()
                    })
                    .fold(0.0_f64, f64::max),
                partial_bands_alpha: reference.partial[0],
                partial_bands_beta: reference.partial[1],
                coupling,
            },
        })
    }

    /// The occupation response to `delta_n = (δN_α, δN_β)`.
    fn response(
        &self,
        reference: &SpinReferenceState,
        delta_n: [f64; 2],
    ) -> SpinOccupationResponse {
        let delta_mu = [
            self.hessian[0][0] * delta_n[0] + self.hessian[0][1] * delta_n[1],
            self.hessian[1][0] * delta_n[0] + self.hessian[1][1] * delta_n[1],
        ];
        let dimension = 2 * reference.bands();
        let mut delta_f = vec![0.0_f64; dimension];
        for (slot, value) in delta_f.iter_mut().enumerate() {
            *value = delta_mu[0] * self.response_vectors[0][slot]
                + delta_mu[1] * self.response_vectors[1][slot];
        }
        SpinOccupationResponse { delta_f, delta_mu }
    }

    /// Condense one response into `(∂ρ_A, ∂m_A)`.
    ///
    /// The two per-channel densities are assembled from the SAME `δf` and
    /// condensed against the SCF's own overlap (design §16.2b's ONE metric), so
    /// `Σ_A` of the pair is `δN_α ± δN_β` exactly — which is the sum rule the
    /// report then MEASURES.
    fn condense(
        reference: &SpinReferenceState,
        partition: &AtomPartition<'_>,
        response: &SpinOccupationResponse,
    ) -> Result<CondensedPair> {
        let bands = reference.bands();
        let mut condensed: Vec<Vec<f64>> = Vec::with_capacity(2);
        for spin in 0..2 {
            let weights = &response.delta_f[spin * bands..(spin + 1) * bands];
            let density = weighted_band_density(&reference.coefficients[spin], weights)?;
            condensed.push(partition.condense(&density)?);
        }
        let beta = condensed.pop().expect("two channels");
        let alpha = condensed.pop().expect("two channels");
        Ok(CondensedPair {
            charge: alpha.iter().zip(beta.iter()).map(|(a, b)| a + b).collect(),
            spin: alpha.iter().zip(beta.iter()).map(|(a, b)| a - b).collect(),
        })
    }
}

/// `[Cᵀ M C]_nn = Σ_{μν} C_{μn} M_{μν} C_{νn}` for one band.
fn sandwich(image: &Matrix, coefficients: &Matrix, band: usize) -> f64 {
    let nao = image.nrows();
    let mut total = 0.0_f64;
    for row in 0..nao {
        let left = coefficients[(row, band)];
        if left == 0.0 {
            continue;
        }
        let mut inner = 0.0_f64;
        for column in 0..nao {
            inner += image[(row, column)] * coefficients[(column, band)];
        }
        total += left * inner;
    }
    total
}

/// Solve `a x = b` for each right-hand side in `rhs`, in place, by Gaussian
/// elimination with partial pivoting.
///
/// Returns `min|pivot| / max|pivot|` — a CONDITIONING MEASUREMENT the report
/// carries, so an ill-posed system is visible in the result rather than only
/// in the answer's last digits. A pivot that is exactly zero (or non-finite)
/// is an [`GxtbError::InvalidInput`]: the occupation system of (18.19) is
/// `I + ΘG` and can only be singular if the kernel has an eigenvalue at
/// `−Θ⁻¹`, which is a statement about the reference state.
fn solve_dense(mut a: Vec<Vec<f64>>, rhs: &mut [Vec<f64>]) -> Result<f64> {
    let n = a.len();
    let mut smallest = f64::INFINITY;
    let mut largest = 0.0_f64;
    for step in 0..n {
        let mut pivot_row = step;
        let mut best = a[step][step].abs();
        for row in (step + 1)..n {
            let candidate = a[row][step].abs();
            if candidate > best {
                best = candidate;
                pivot_row = row;
            }
        }
        if !(best > 0.0) || !best.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "the spin occupation system (theory 18.19) is singular at pivot {step} of {n} \
                 (|pivot| = {best:.3e}): the coupled kernel has an eigenvalue at -Theta^-1, which \
                 is a property of the reference state and not a tolerance"
            )));
        }
        if pivot_row != step {
            a.swap(step, pivot_row);
            for vector in rhs.iter_mut() {
                vector.swap(step, pivot_row);
            }
        }
        smallest = smallest.min(best);
        largest = largest.max(best);
        for row in (step + 1)..n {
            let factor = a[row][step] / a[step][step];
            if factor == 0.0 {
                continue;
            }
            for column in step..n {
                let value = a[step][column];
                a[row][column] -= factor * value;
            }
            for vector in rhs.iter_mut() {
                vector[row] -= factor * vector[step];
            }
        }
    }
    for vector in rhs.iter_mut() {
        for row in (0..n).rev() {
            let mut value = vector[row];
            for column in (row + 1)..n {
                value -= a[row][column] * vector[column];
            }
            vector[row] = value / a[row][row];
        }
    }
    Ok(if largest > 0.0 {
        smallest / largest
    } else {
        0.0
    })
}

/// Invert the 2×2 spin susceptance of (18.18) after removing its scale.
/// [Jeannerod, Louvet and Muller](https://doi.org/10.1090/S0025-5718-2013-02679-8)
/// analyze the compensated determinant.
fn invert_two_by_two(s: &[[f64; 2]; 2]) -> Result<[[f64; 2]; 2]> {
    if s.iter().flatten().any(|x| !x.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the 2x2 spin susceptance contains a non-finite component".into(),
        ));
    }
    let scale = s.iter().flatten().fold(0.0_f64, |scale, x| scale.max(x.abs()));
    let normalized = if scale > 0.0 {
        s.map(|row| row.map(|x| x / scale))
    } else {
        *s
    };
    let [[a, b], [c, d]] = normalized;
    let cross = b * c;
    let cross_error = b.mul_add(c, -cross);
    let determinant = a.mul_add(d, -cross) - cross_error;
    if determinant.abs() <= f64::EPSILON {
        return Err(GxtbError::InvalidInput(format!(
            "the 2x2 spin susceptance S_{{sigma tau}} = dN_sigma/dmu_tau is singular \
             (normalized det = {determinant:.6e}, component scale {scale:.6e}); H = S^-1 \
             of theory 18.18 does not exist for this reference state"
        )));
    }
    let inverse = [[d, -b], [-c, a]].map(|row| row.map(|x| (x / determinant) / scale));
    if inverse.iter().flatten().any(|x| !x.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the inverse of the 2x2 spin susceptance exceeds the floating-point range".into(),
        ));
    }
    Ok(inverse)
}

#[cfg(test)]
mod susceptibility_inverse_tests {
    use super::*;

    #[test]
    fn spin_susceptance_inversion_is_scaled_and_preserves_spin_permutation() {
        let (sin, cos) = 0.44_f64.sin_cos();
        let axes = [[cos, -sin], [sin, cos]];
        let eigenvalues = [0.7, 2.4];
        let spectral = |f: fn(f64) -> f64| -> [[f64; 2]; 2] {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    (0..2).map(|k| axes[i][k] * f(eigenvalues[k]) * axes[j][k]).sum()
                })
            })
        };
        let s = spectral(|x| x);
        let reference = spectral(f64::recip);
        let mut max_residual = 0.0_f64;
        for scale in [1.0e-280, 1.0e-160, 1.0, 1.0e160, 1.0e280] {
            let input = s.map(|row| row.map(|x| x * scale));
            let actual = invert_two_by_two(&input)
                .unwrap()
                .map(|row| row.map(|x| x * scale));
            let exchanged = [[input[1][1], input[1][0]], [input[0][1], input[0][0]]];
            let swapped = invert_two_by_two(&exchanged)
                .unwrap()
                .map(|row| row.map(|x| x * scale));
            for i in 0..2 {
                for j in 0..2 {
                    assert!((actual[i][j] - reference[i][j]).abs() < 2.0e-14);
                    assert!((actual[i][j] - swapped[1 - i][1 - j]).abs() < 2.0e-14);
                    let product: f64 = (0..2).map(|k| s[i][k] * actual[k][j]).sum();
                    let identity = f64::from(u8::from(i == j));
                    max_residual = max_residual.max((product - identity).abs());
                }
            }
            let rank_one = axes.map(|row| axes.map(|column| scale * row[0] * column[0]));
            assert!(invert_two_by_two(&rank_one).unwrap_err().to_string().contains("singular"));
        }
        assert!(max_residual < 2.0e-14);
        assert!(invert_two_by_two(&[[f64::NAN, 0.0], [0.0, 1.0]]).is_err());
        assert!(invert_two_by_two(&[[1.0e-310, 0.0], [0.0, 1.0e-310]]).is_err());
        println!("spin susceptance inverse: maximum scaled residual {max_residual:.3e}");
    }
}

// ---------------------------------------------------------------------------
// Route 3: the frozen-orbital (kT to 0) spin descriptors
// ---------------------------------------------------------------------------

/// Route 3 (theory §18.8): the per-spin frontier algebra.
///
/// At `kT = 0` the free energy is piecewise LINEAR in `(N_α, N_β)` with a kink
/// at every integer, so there is no curvature to report and every second-order
/// number here is an explicit UNIT-STEP difference — which is exactly what
/// Parr–Pearson's `η = IP − EA` is. The steps are written into the result
/// type's documentation and into theory (18.28)–(18.30); the `½` of `η_NN` and
/// `η_SS` against the `¼` of `η_NS` is a consequence of a unit step in `N` or
/// `M` moving each channel by a HALF electron while the mixed stencil moves a
/// WHOLE one.
///
/// # Errors
/// * [`GxtbError::NotImplemented`] with finite-temperature conceptual-DFT descriptors for a PERIODIC state.
/// * [`GxtbError::InvalidInput`] when a channel has no HOMO (no electrons) or
///   no LUMO (a complete filling), or the state carries no orbital analysis.
pub fn spin_frozen_orbital_descriptors(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<SpinConceptualReport> {
    refuse_periodic(
        &generated.scc_potential.molecule,
        "frozen-orbital spin-channel",
    )?;
    let analysis = generated.electronic_state.orbital_analysis()?;
    let (alpha, beta, unrestricted) = match (&analysis.alpha, &analysis.beta) {
        (Some(alpha), Some(beta)) => (alpha, beta, true),
        _ => {
            let set = analysis.restricted.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "frozen-orbital spin descriptors: the state carries neither a restricted nor \
                     a per-spin orbital analysis"
                        .to_string(),
                )
            })?;
            (set, set, false)
        }
    };

    let partition = AtomPartition::from_state(generated)?;
    let mut warnings = Vec::new();
    // The per-channel read-out lives in its own scope so the closure's mutable
    // borrow of `warnings` ends where the closure does, without a `drop` call.
    let ((mu_alpha, gap_alpha, f_alpha), (mu_beta, gap_beta, f_beta)) = {
        let mut channel = |set: &crate::calculator::OrbitalSet,
                           label: &str|
         -> Result<(f64, f64, Vec<f64>)> {
            let homo = set.homo.ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "frozen-orbital spin descriptors: the {label} channel has no occupied orbital, so \
                     it has no chemical potential"
                ))
            })?;
            let lumo = set.lumo.ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "frozen-orbital spin descriptors: every orbital of the {label} channel is \
                     occupied, so it has no LUMO"
                ))
            })?;
            let eps_homo = set.energies[homo];
            let eps_lumo = set.energies[lumo];
            // f^sigma = 1/2 (q^{HOMO} + q^{LUMO}) of (18.31), condensed from ONE
            // density matrix so the sum rule below measures the condensation.
            let (donor, donor_block) = super::frozen_orbital::frontier_ensemble_weights(set, homo);
            let (acceptor, acceptor_block) =
                super::frozen_orbital::frontier_ensemble_weights(set, lumo);
            let weights: Vec<f64> = donor
                .iter()
                .zip(&acceptor)
                .map(|(a, b)| 0.5 * (a + b))
                .collect();
            if donor_block.len() > 1 || acceptor_block.len() > 1 {
                warnings.push(format!("MODEL [conceptual] {label} degenerate frontier blocks: HOMO {donor_block:?}, LUMO {acceptor_block:?}; normalized equal-weight block projectors define the ensemble density."));
            }
            let density = weighted_band_density(&set.coefficients, &weights)?;
            let condensed = partition.condense(&density)?;
            if eps_lumo > 0.0 {
                warnings.push(format!(
                    "the {label} LUMO lies at {eps_lumo:.6e} Eh > 0, so that channel's Koopmans \
                     electron affinity is NEGATIVE and mu_{label} inherits the sign"
                ));
            }
            Ok((0.5 * (eps_homo + eps_lumo), eps_lumo - eps_homo, condensed))
        };
        (channel(alpha, "alpha")?, channel(beta, "beta")?)
    };

    let kt = options.resolved_electronic_kt();
    if kt > 0.0 {
        warnings.push(format!(
            "this state was converged at kT = {kt:.4e} Eh, but the frozen-orbital spin route \
             reports each mu_sigma as that channel's HOMO/LUMO MIDPOINT, which is not the SCF's \
             per-spin Fermi level; the grand-canonical spin route is the one that reports those"
        ));
    }

    // (18.28)-(18.30). The steps are stated, because a kink has no
    // step-independent second derivative.
    let eta_nn = 0.5 * (gap_alpha + gap_beta);
    let eta_ss = eta_nn;
    let eta_ns = 0.25 * (gap_alpha - gap_beta);

    // (18.31). The four vectors are built from f^alpha and f^beta by the
    // dN_sigma bookkeeping of the constraint, so at THIS level of theory
    // f^{mN} == f^{rhoM} and f^{rhoN} == f^{mM} exactly — the
    // independent-particle degeneracy, which the report MEASURES.
    let half_sum: Vec<f64> = f_alpha
        .iter()
        .zip(f_beta.iter())
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let half_difference: Vec<f64> = f_alpha
        .iter()
        .zip(f_beta.iter())
        .map(|(a, b)| 0.5 * (a - b))
        .collect();

    let (converged, residual, iterations) = scf_convergence(generated);
    if !converged {
        warnings.push(format!(
            "the SCF behind the frozen-orbital spin descriptors did not converge (residual \
             {residual:.3e} after {iterations} cycles); the frontier energies are those of the \
             LAST iterate"
        ));
    }

    let alpha_electrons = generated
        .electronic_state
        .alpha_electron_count
        .map(|value| value as f64);
    let beta_electrons = generated
        .electronic_state
        .beta_electron_count
        .map(|value| value as f64);
    let (electrons, magnetization) = match (alpha_electrons, beta_electrons) {
        (Some(a), Some(b)) => (a + b, a - b),
        _ => (
            generated
                .electronic_state
                .electron_count
                .map(|count| count as f64)
                .unwrap_or(f64::NAN),
            0.0,
        ),
    };
    let open_shell = unrestricted || magnetization != 0.0;
    if !open_shell {
        warnings.push(
            "the reference state is CLOSED SHELL: mu_S and eta_NS are identically zero here and \
             the two mixed condensed vectors vanish (theory 18.5)"
                .to_string(),
        );
    }

    finish(SpinRouteOutput {
        route: SpinConceptualRoute::FrozenOrbital {
            alpha_gap: gap_alpha,
            beta_gap: gap_beta,
        },
        chemical_potential_alpha: mu_alpha,
        chemical_potential_beta: mu_beta,
        hardness: Some(eta_nn),
        spin_hardness: Some(eta_ss),
        charge_spin_coupling: Some(eta_ns),
        // The frozen-orbital H is DIAGONAL, so the two builds of (18.8) are
        // the same expression and there is nothing independent to compare;
        // reporting a second number here would not be a Maxwell check.
        charge_spin_coupling_transpose: None,
        independent_particle_hardness: None,
        independent_particle_spin_hardness: None,
        charge_fukui: half_sum.clone(),
        spin_fukui: half_difference.clone(),
        charge_response_to_spin: half_difference,
        magnetization_fukui: half_sum,
        kernel_asymmetry: 0.0,
        hessian_asymmetry: 0.0,
        // No linear system is solved on this route, so there is no constraint
        // residual to report; the sum rules are the whole measurement here.
        constraint_residual: 0.0,
        electron_count: electrons,
        magnetization,
        open_shell,
        converged,
        provenance: Provenance::from_convergence(converged, residual, iterations),
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Route 2: the integer (N, M) finite difference
// ---------------------------------------------------------------------------

/// One probe on the integer lattice.
struct SpinProbe {
    label: String,
    free_energy: f64,
    charge_populations: Vec<f64>,
    spin_populations: Vec<f64>,
    electrons: f64,
    magnetization: f64,
    converged: bool,
    residual: f64,
    iterations: usize,
}

/// Route 2 (theory §18.7): up to seven converged SCFs on the integer `(N, M)`
/// lattice.
///
/// This is a FINITE DIFFERENCE by definition — `A(N, M)` at neighbouring
/// integer spin states has no closed form — so the report carries
/// [`Provenance::FiniteDifference`], exactly as the charge route does and for
/// exactly the same reason (design §15(e) refuses FD provenance in a production
/// assembly, not an observable whose definition IS a difference).
///
/// The stencil is forced by parity: `N` and `M` are both `N_α ± N_β`, so they
/// share parity and **there is no `ΔN = ±1` step at fixed `M`**. Hence `μ_S`
/// and `η_SS` come from the `ΔM = ±2` column and `η_NS` from the four
/// `(N ± 1, M ± 1)` corners, while `η_NN` is reported as ABSENT rather than as
/// the contaminated combination those corners would give.
///
/// Corners that coincide under the spin symmetry `A(M) = A(−M)` are run ONCE
/// (a doublet's `M − 2 = −1` is the doublet itself); the route reports how many
/// distinct SCFs it ran.
///
/// # Errors
/// * [`GxtbError::NotImplemented`] with finite-temperature conceptual-DFT descriptors for a PERIODIC state.
/// * [`GxtbError::InvalidInput`] when a corner of the stencil is not a
///   representable state (a negative electron count in a channel), or a probe
///   filled a different `(N, M)` than its charge and multiplicity imply.
pub fn spin_finite_difference_descriptors(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<SpinConceptualReport> {
    refuse_periodic(molecule, "finite-difference spin-channel")?;

    // Non-convergence must reach the RESULT (design §2.2 case (c)); it is named
    // on `converged`, `provenance` and `warnings` below.
    let mut probe_options = options.clone();
    probe_options.permit_unconverged_scf = true;

    let base_charge = molecule.total_charge();
    let base_multiplicity = molecule.spin_multiplicity();
    let base_m = i64::from(base_multiplicity) - 1;

    let mut cache: Vec<((i32, u8), SpinProbe)> = Vec::new();
    let probe = |charge: i32,
                 magnetization: i64,
                 label: &str,
                 cache: &mut Vec<((i32, u8), SpinProbe)>|
     -> Result<usize> {
        let multiplicity = u8::try_from(magnetization.abs() + 1).map_err(|_| {
            GxtbError::InvalidInput(format!(
                "finite-difference spin descriptors: the {label} corner needs multiplicity \
                 {} , which does not fit a u8",
                magnetization.abs() + 1
            ))
        })?;
        let key = (charge, multiplicity);
        if let Some(index) = cache.iter().position(|(existing, _)| *existing == key) {
            return Ok(index);
        }
        let probe_molecule = Molecule::with_charge_and_multiplicity(
            molecule.atoms().to_vec(),
            charge,
            multiplicity,
        )?;
        let run = run_spin_probe(calculator, &probe_molecule, &probe_options, label)?;
        cache.push((key, run));
        Ok(cache.len() - 1)
    };

    let reference = probe(base_charge, base_m, "reference (N, M)", &mut cache)?;
    let spin_up = probe(base_charge, base_m + 2, "(N, M+2)", &mut cache)?;
    let spin_down = probe(base_charge, base_m - 2, "(N, M-2)", &mut cache)?;
    // charge -1 adds an electron: (N+1). charge +1 removes one: (N-1).
    let corner_pp = probe(base_charge - 1, base_m + 1, "(N+1, M+1)", &mut cache)?;
    let corner_pm = probe(base_charge - 1, base_m - 1, "(N+1, M-1)", &mut cache)?;
    let corner_mp = probe(base_charge + 1, base_m + 1, "(N-1, M+1)", &mut cache)?;
    let corner_mm = probe(base_charge + 1, base_m - 1, "(N-1, M-1)", &mut cache)?;

    let electrons = cache[reference].1.electrons;
    let magnetization = cache[reference].1.magnetization;
    let atoms = cache[reference].1.charge_populations.len();
    for (_, run) in &cache {
        if run.charge_populations.len() != atoms {
            return Err(GxtbError::DimensionMismatch {
                context: format!("finite-difference spin descriptors: {} probe", run.label),
                expected: format!("{atoms} atoms"),
                actual: format!("{} atoms", run.charge_populations.len()),
            });
        }
    }
    // MEASURED, not assumed: each corner must really be the state its charge
    // and multiplicity name, or every difference below is over the wrong step.
    for (index, expected_n, expected_m) in [
        (spin_up, electrons, magnetization + 2.0),
        (spin_down, electrons, magnetization - 2.0),
        (corner_pp, electrons + 1.0, magnetization + 1.0),
        (corner_pm, electrons + 1.0, magnetization - 1.0),
        (corner_mp, electrons - 1.0, magnetization + 1.0),
        (corner_mm, electrons - 1.0, magnetization - 1.0),
    ] {
        let run = &cache[index].1;
        // A(M) = A(-M): a corner reached through the spin symmetry carries
        // |M| and that is the state that was solved, so the CHECK is on |M|.
        if run.electrons != expected_n || run.magnetization != expected_m.abs() {
            return Err(GxtbError::InvalidInput(format!(
                "finite-difference spin descriptors: the {} probe filled (N, M) = ({}, {}), not \
                 the ({expected_n}, {}) its charge and multiplicity imply; the differences below \
                 would be over the wrong step",
                run.label,
                run.electrons,
                run.magnetization,
                expected_m.abs()
            )));
        }
    }

    let a = |index: usize| cache[index].1.free_energy;
    // (18.24): step 2 in M, so /(2*h) for the first derivative and /h^2 for
    // the second, with h = 2 — both /4.
    //
    // On a DOUBLET reference these two come out numerically EQUAL, and that is
    // a consequence rather than a coincidence: `M - 2 = -1` is the reference
    // itself by the spin symmetry `A(M) = A(-M)`, so `A(M-2) = A(M)` and both
    // expressions collapse to `[A(M+2) - A(M)]/4`. A reader who sees
    // `mu_S == eta_SS` on a radical is looking at that identity, not at a
    // copied variable.
    let mu_s = (a(spin_up) - a(spin_down)) / 4.0;
    let eta_ss = (a(spin_up) - 2.0 * a(reference) + a(spin_down)) / 4.0;
    // (18.25): the mixed stencil, h_N = h_M = 1, so /(4 h_N h_M).
    let eta_ns = (a(corner_pp) - a(corner_pm) - a(corner_mp) + a(corner_mm)) / 4.0;
    let mu_n = (a(corner_pp) + a(corner_pm) - a(corner_mp) - a(corner_mm)) / 4.0;

    // (18.26): the four condensed vectors, from the SAME four corners.
    let mut charge_fukui = Vec::with_capacity(atoms);
    let mut spin_fukui = Vec::with_capacity(atoms);
    let mut charge_response = Vec::with_capacity(atoms);
    let mut magnetization_fukui = Vec::with_capacity(atoms);
    for atom in 0..atoms {
        let p = |index: usize| cache[index].1.charge_populations[atom];
        let m = |index: usize| cache[index].1.spin_populations[atom];
        charge_fukui.push((p(corner_pp) + p(corner_pm) - p(corner_mp) - p(corner_mm)) / 4.0);
        spin_fukui.push((m(corner_pp) + m(corner_pm) - m(corner_mp) - m(corner_mm)) / 4.0);
        charge_response.push((p(corner_pp) - p(corner_pm) + p(corner_mp) - p(corner_mm)) / 4.0);
        magnetization_fukui.push((m(corner_pp) - m(corner_pm) + m(corner_mp) - m(corner_mm)) / 4.0);
    }

    let mut warnings = Vec::new();
    let mut converged = true;
    let mut residual = 0.0_f64;
    let mut iterations = 0usize;
    for (_, run) in &cache {
        converged &= run.converged;
        residual = residual.max(run.residual);
        iterations += run.iterations;
        if !run.converged {
            warnings.push(format!(
                "the {} SCF of the (N, M) finite difference did NOT converge (residual {:.3e} \
                 after {} cycles); every descriptor below differences that last iterate",
                run.label, run.residual, run.iterations
            ));
        }
    }
    let open_shell = magnetization != 0.0;
    if !open_shell {
        warnings.push(
            "the reference state is CLOSED SHELL: the (N+1, M+1) and (N+1, M-1) corners are the \
             SAME determinant by the spin symmetry A(M) = A(-M), so eta_NS and both mixed \
             condensed vectors are identically zero here (theory 18.5)"
                .to_string(),
        );
    }

    finish(SpinRouteOutput {
        route: SpinConceptualRoute::FiniteDifference {
            spin_step: 2.0,
            charge_step: 1.0,
            probes: cache.len(),
        },
        // This route differences (N, M) and never sees a per-spin Fermi level,
        // so mu_alpha and mu_beta are RECONSTRUCTED — and legitimately, not
        // invented: N_alpha = (N + M)/2 makes d/dN_alpha = d/dN + d/dM exactly,
        // so mu_alpha = mu_N + mu_S is the chain rule of (18.1) and not an
        // approximation. The identity is exact by construction here, which is
        // why `constraint_residual` (the real measurement) is 0 on this route
        // rather than a restatement of this line.
        chemical_potential_alpha: mu_n + mu_s,
        chemical_potential_beta: mu_n - mu_s,
        hardness: None,
        spin_hardness: Some(eta_ss),
        charge_spin_coupling: Some(eta_ns),
        charge_spin_coupling_transpose: None,
        independent_particle_hardness: None,
        independent_particle_spin_hardness: None,
        charge_fukui,
        spin_fukui,
        charge_response_to_spin: charge_response,
        magnetization_fukui,
        kernel_asymmetry: 0.0,
        hessian_asymmetry: 0.0,
        constraint_residual: 0.0,
        electron_count: electrons,
        magnetization,
        open_shell,
        converged,
        provenance: Provenance::from_convergence_with(
            Provenance::FiniteDifference { step: 1.0 },
            converged,
            residual,
            iterations,
        ),
        warnings,
    })
}

/// One SCF on the integer lattice, with its free energy and both Mulliken
/// population vectors.
fn run_spin_probe(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    label: &str,
) -> Result<SpinProbe> {
    let (result, generated) =
        calculator.calculate_with_generated_state(molecule, options.clone())?;
    let partition = AtomPartition::from_state(&generated)?;
    let state = &generated.electronic_state;
    let (charge_populations, spin_populations, electrons, magnetization) =
        match (state.alpha_density.as_ref(), state.beta_density.as_ref()) {
            (Some(alpha), Some(beta)) => {
                let pa = partition.condense(alpha)?;
                let pb = partition.condense(beta)?;
                let charge = pa.iter().zip(pb.iter()).map(|(a, b)| a + b).collect();
                let spin = pa.iter().zip(pb.iter()).map(|(a, b)| a - b).collect();
                let na = state
                    .alpha_electron_count
                    .ok_or_else(|| missing("alpha electron count"))?
                    as f64;
                let nb = state
                    .beta_electron_count
                    .ok_or_else(|| missing("beta electron count"))? as f64;
                (charge, spin, na + nb, na - nb)
            }
            _ => {
                let density = state
                    .density
                    .as_ref()
                    .ok_or_else(|| missing("converged density"))?;
                let charge = partition.condense(density)?;
                let atoms = charge.len();
                let electrons = state
                    .electron_count
                    .ok_or_else(|| missing("electron count"))?
                    as f64;
                (charge, vec![0.0; atoms], electrons, 0.0)
            }
        };
    let (converged, residual, iterations) = scf_convergence(&generated);
    Ok(SpinProbe {
        label: label.to_string(),
        // The MERMIN free energy, whose (N, M) derivatives are the chemical
        // potentials (theory 17.1); differencing E at kT > 0 would give
        // different — and wrong — numbers.
        free_energy: result.energy.free_energy(),
        charge_populations,
        spin_populations,
        electrons,
        magnetization,
        converged,
        residual,
        iterations,
    })
}

// ---------------------------------------------------------------------------
// Shared assembly
// ---------------------------------------------------------------------------

/// What one route produced, before the shared algebra and the measurements are
/// attached.
struct SpinRouteOutput {
    route: SpinConceptualRoute,
    chemical_potential_alpha: f64,
    chemical_potential_beta: f64,
    hardness: Option<f64>,
    spin_hardness: Option<f64>,
    charge_spin_coupling: Option<f64>,
    charge_spin_coupling_transpose: Option<f64>,
    independent_particle_hardness: Option<f64>,
    independent_particle_spin_hardness: Option<f64>,
    charge_fukui: Vec<f64>,
    spin_fukui: Vec<f64>,
    charge_response_to_spin: Vec<f64>,
    magnetization_fukui: Vec<f64>,
    kernel_asymmetry: f64,
    hessian_asymmetry: f64,
    constraint_residual: f64,
    electron_count: f64,
    magnetization: f64,
    open_shell: bool,
    converged: bool,
    provenance: Provenance,
    warnings: Vec<String>,
}

/// Attach the shared algebra and MEASURE every identity.
fn finish(output: SpinRouteOutput) -> Result<SpinConceptualReport> {
    let SpinRouteOutput {
        route,
        chemical_potential_alpha,
        chemical_potential_beta,
        hardness,
        spin_hardness,
        charge_spin_coupling,
        charge_spin_coupling_transpose,
        independent_particle_hardness,
        independent_particle_spin_hardness,
        charge_fukui,
        spin_fukui,
        charge_response_to_spin,
        magnetization_fukui,
        kernel_asymmetry,
        hessian_asymmetry,
        constraint_residual,
        electron_count,
        magnetization,
        open_shell,
        converged,
        provenance,
        mut warnings,
    } = output;

    let atoms = charge_fukui.len();
    for (label, vector) in [
        ("spin Fukui dm/dN", &spin_fukui),
        ("charge response drho/dM", &charge_response_to_spin),
        ("magnetization Fukui dm/dM", &magnetization_fukui),
    ] {
        if vector.len() != atoms {
            return Err(GxtbError::DimensionMismatch {
                context: format!("spin conceptual descriptors: condensed {label}"),
                expected: format!("{atoms} atoms"),
                actual: format!("{} atoms", vector.len()),
            });
        }
    }

    let mu_n = 0.5 * (chemical_potential_alpha + chemical_potential_beta);
    let mu_s = 0.5 * (chemical_potential_alpha - chemical_potential_beta);

    let resolvable = spin_hardness
        .map(|eta| eta.is_finite() && eta.abs() >= SPIN_HARDNESS_FLOOR)
        .unwrap_or(false);
    if let Some(eta) = spin_hardness
        && !resolvable
    {
        warnings.push(format!(
            "the {} spin hardness is {eta:.6e} Eh, below the {SPIN_HARDNESS_FLOOR:.1e} floor: \
             the spin softness S_SS = 1/eta_SS is WITHHELD rather than divided, and the local \
             spin softness with it",
            route.label()
        ));
    }
    let spin_softness = resolvable.then(|| 1.0 / spin_hardness.expect("resolvable implies Some"));
    let local_spin_softness =
        spin_softness.map(|s| magnetization_fukui.iter().map(|value| s * value).collect());

    let sum_rules = SpinFukuiSumRules {
        charge_from_charge: charge_fukui.iter().sum(),
        spin_from_charge: spin_fukui.iter().sum(),
        charge_from_spin: charge_response_to_spin.iter().sum(),
        spin_from_spin: magnetization_fukui.iter().sum(),
    };

    let maxwell_residual = match (charge_spin_coupling, charge_spin_coupling_transpose) {
        (Some(first), Some(second)) => (first - second).abs(),
        _ => 0.0,
    };
    let identities = SpinConceptualIdentities {
        maxwell_residual,
        kernel_asymmetry,
        hessian_asymmetry,
        constraint_residual,
        spin_softness_reciprocal: match (spin_softness, spin_hardness) {
            (Some(s), Some(eta)) => (s * eta - 1.0).abs(),
            _ => 0.0,
        },
        fukui_sum_worst: sum_rules.worst_deviation(),
    };

    let exact = identities.worst_exact();
    if !(exact <= super::CONCEPTUAL_IDENTITY_TOLERANCE) {
        warnings.push(format!(
            "a spin conceptual-DFT algebraic identity residual is {exact:.3e}, above {:.1e} \
             ({identities:?}); the returned descriptors are not consistent with one another",
            super::CONCEPTUAL_IDENTITY_TOLERANCE
        ));
    }
    if !(maxwell_residual <= SPIN_MAXWELL_TOLERANCE) {
        warnings.push(format!(
            "the charge-spin Maxwell relation d(mu_S)/dN = d(mu_N)/dM is violated by \
             {maxwell_residual:.3e} Eh, above {SPIN_MAXWELL_TOLERANCE:.1e}: the per-spin Hessian \
             is NOT symmetric (asymmetry {hessian_asymmetry:.3e}, kernel asymmetry \
             {kernel_asymmetry:.3e}). Both builds are REPORTED as computed and neither is \
             symmetrised"
        ));
    }
    let sum_worst = identities.fukui_sum_worst;
    if !(sum_worst <= SPIN_FUKUI_SUM_RULE_TOLERANCE) {
        warnings.push(format!(
            "a spin Fukui sum rule is violated by {sum_worst:.3e}, above \
             {SPIN_FUKUI_SUM_RULE_TOLERANCE:.1e} ({sum_rules:?}); the vectors are REPORTED as \
             computed and NOT normalised"
        ));
    }

    Ok(SpinConceptualReport {
        route,
        global: SpinGlobalDescriptors {
            chemical_potential_alpha,
            chemical_potential_beta,
            chemical_potential: mu_n,
            spin_chemical_potential: mu_s,
            hardness,
            spin_hardness,
            charge_spin_coupling,
            charge_spin_coupling_transpose,
            spin_softness,
            independent_particle_hardness,
            independent_particle_spin_hardness,
        },
        condensed: SpinCondensedFukui {
            charge_fukui,
            spin_fukui,
            charge_response_to_spin,
            magnetization_fukui,
            local_spin_softness,
            sum_rules,
        },
        identities,
        electron_count,
        magnetization,
        open_shell,
        converged: converged
            && exact <= super::CONCEPTUAL_IDENTITY_TOLERANCE
            && maxwell_residual <= SPIN_MAXWELL_TOLERANCE
            && sum_worst <= SPIN_FUKUI_SUM_RULE_TOLERANCE,
        provenance,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, CoordinateUnit};
    use crate::parameters::ParameterStore;
    use crate::response::solver::FermiDiracSmearing;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    /// The OPEN-SHELL fixture every gate here runs on. A closed shell makes
    /// every spin descriptor identically zero (theory 18.5), so a green suite
    /// on water would prove nothing.
    fn water_cation() -> Molecule {
        Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
            .expect("water cation doublet")
    }

    /// A distorted planar CH3 radical (bohr, doublet) -- off any symmetry
    /// stationary point, so the two spin channels differ in every block.
    fn ch3() -> Molecule {
        let atom = |atomic_number: u8, position: [f64; 3]| Atom {
            atomic_number,
            position,
        };
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.02, -0.01, 0.06]),
                atom(1, [2.05, 0.11, -0.04]),
                atom(1, [-1.00, 1.76, 0.02]),
                atom(1, [-1.06, -1.73, -0.01]),
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    fn smeared_options(kelvin: f64) -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.electronic_kt = Some(kelvin * crate::scf::KT_PER_KELVIN);
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
        options
    }

    fn cold_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options
    }

    /// The FINITE-DIFFERENCE reference the Richardson gate of theory 18.9(6)
    /// runs against: the NONLINEAR frozen-orbital self-consistency at a shifted
    /// pair of chemical potentials.
    ///
    /// It shares NOTHING with the production path of (18.15)-(18.19) — no `G`,
    /// no linearisation, no dense solve, no 2x2 inverse. It refills with the
    /// true Fermi function at the levels the EXACT AO kernel produces, so a
    /// mis-assembled `G` (a transposed MO projection, a channel swapped, a
    /// dropped band column) shows up here and nowhere else.
    ///
    /// `#[cfg(test)]` on purpose: design §15 forbids production finite differences.
    fn nonlinear_electron_counts(
        generated: &mut GeneratedScfState,
        options: &GeneratedScfOptions,
        reference: &SpinReferenceState,
        kt: f64,
        mu: [f64; 2],
        damping: f64,
    ) -> Option<[f64; 2]> {
        let bands = reference.bands();
        let nao = reference.coefficients[0].nrows();
        let smearing = [
            FermiDiracSmearing::new(kt, mu[0], 1.0).expect("alpha smearing"),
            FermiDiracSmearing::new(kt, mu[1], 1.0).expect("beta smearing"),
        ];
        let mut occupations = reference.occupations.clone();
        let mut converged = false;
        for _ in 0..4000 {
            let mut density = [Matrix::zeros(nao, nao), Matrix::zeros(nao, nao)];
            for spin in 0..2 {
                let delta: Vec<f64> = occupations[spin]
                    .iter()
                    .zip(reference.occupations[spin].iter())
                    .map(|(now, base)| now - base)
                    .collect();
                density[spin] =
                    weighted_band_density(&reference.coefficients[spin], &delta).expect("density");
            }
            let images = {
                let state = &generated.electronic_state;
                let potential = &mut generated.scc_potential;
                let (alpha, beta) = ucphf_analytic_kernel_apply(
                    state,
                    potential,
                    options,
                    &reference.base[0],
                    &reference.base[1],
                    &density[0],
                    &density[1],
                )
                .expect("kernel");
                [alpha, beta]
            };
            let mut change = 0.0_f64;
            for spin in 0..2 {
                for band in 0..bands {
                    let shift = sandwich(&images[spin], &reference.coefficients[spin], band);
                    let target = smearing[spin].occupation(reference.energies[spin][band] + shift);
                    let step = damping * (target - occupations[spin][band]);
                    occupations[spin][band] += step;
                    change = change.max(step.abs());
                }
            }
            if !change.is_finite() || change > 1.0e3 {
                return None;
            }
            if change < 1.0e-15 {
                converged = true;
                break;
            }
        }
        converged.then(|| {
            [
                occupations[0].iter().sum::<f64>(),
                occupations[1].iter().sum::<f64>(),
            ]
        })
    }

    /// Gate 1 (theory 18.9 items 1-3): the four sum rules, the Maxwell
    /// relation and the kernel's own symmetry, on TWO open-shell fixtures.
    ///
    /// Every number the module docs quote is printed here, because design §15's
    /// rule is that a tolerance is calibrated by measurement.
    ///
    /// **What would still pass if the implementation returned nothing:**
    /// nothing. The gate asserts the fixture is open shell, that `mu_S`, the
    /// spin Fukui vector and `eta_NS` are resolvably nonzero, and that the
    /// coupled kernel itself has a resolvable scale — a route returning zeros
    /// fails on all four before any identity is looked at.
    #[test]
    fn the_grand_canonical_spin_descriptors_close_their_sum_rules_and_the_maxwell_relation() {
        let calculator = calculator();
        for (label, molecule) in [("H2O+", water_cation()), ("CH3", ch3())] {
            let options = smeared_options(20000.0);
            let mut generated = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("smeared open-shell SCF");
            let report = spin_grand_canonical_descriptors(&mut generated, &options)
                .expect("grand-canonical spin descriptors");
            let SpinConceptualRoute::GrandCanonical(diagnostics) = report.route else {
                panic!("the report must carry the grand-canonical spin route");
            };
            eprintln!(
                "finite-temperature conceptual-DFT descriptors spin route 1 {label}: nao {} kT {:.4e} D_a {:.6e} D_b {:.6e} cols {} \
                 dropped {:.3e} |G| {:.6e} G-asym {:.3e} min-pivot {:.3e} fill-defect {:.3e}",
                generated.ao_count,
                diagnostics.electronic_kt,
                diagnostics.dos_alpha,
                diagnostics.dos_beta,
                diagnostics.kernel_columns,
                diagnostics.kernel_dropped_weight,
                diagnostics.kernel_max_abs,
                diagnostics.kernel_asymmetry,
                diagnostics.min_pivot,
                diagnostics.reference_filling_defect
            );
            eprintln!(
                "   S {:?}\n   H {:?}",
                diagnostics.susceptance, diagnostics.hessian
            );
            eprintln!(
                "   mu_a {:.6e} mu_b {:.6e} mu_N {:.6e} mu_S {:.6e} eta_NN {:?} eta_SS {:?} \
                 eta_NS {:?} / {:?} IP {:?}",
                report.global.chemical_potential_alpha,
                report.global.chemical_potential_beta,
                report.global.chemical_potential,
                report.global.spin_chemical_potential,
                report.global.hardness,
                report.global.spin_hardness,
                report.global.charge_spin_coupling,
                report.global.charge_spin_coupling_transpose,
                report.global.independent_particle_hardness
            );
            eprintln!(
                "   sums {:?} worst {:.3e} maxwell {:.3e} H-asym {:.3e} spin-Fukui scale {:.3e} \
                 degeneracies {:.3e} / {:.3e} constraint {:.3e}",
                report.condensed.sum_rules,
                report.condensed.sum_rules.worst_deviation(),
                report.identities.maxwell_residual,
                report.identities.hessian_asymmetry,
                report.condensed.spin_fukui_scale(),
                report.condensed.independent_particle_degeneracy(),
                report.condensed.mixed_degeneracy(),
                report.identities.constraint_residual
            );

            // NON-VACUITY first (theory 18.9 item 2).
            assert!(report.open_shell, "{label} must be an open shell");
            assert!(
                report.global.spin_chemical_potential.abs() > 1.0e-2,
                "{label}: mu_S = {:.3e} Eh is not resolvable; every identity below is satisfied \
                 by zero",
                report.global.spin_chemical_potential
            );
            assert!(
                report.condensed.spin_fukui_scale() > 1.0e-2,
                "{label}: the spin Fukui function is flat ({:.3e})",
                report.condensed.spin_fukui_scale()
            );
            assert!(
                report.condensed.magnetization_spread() > 1.0e-2,
                "{label}: dm/dM does not distinguish atoms ({:.3e}); Sum_A = 1 is satisfied by a \
                 uniform vector",
                report.condensed.magnetization_spread()
            );
            assert!(
                diagnostics.kernel_max_abs > 1.0e-2,
                "{label}: the coupled kernel is flat (|G| = {:.3e}), so nothing here separates \
                 the spin channel from the charge one",
                diagnostics.kernel_max_abs
            );

            // The identities, MEASURED.
            assert!(
                report.condensed.sum_rules.worst_deviation() < SPIN_FUKUI_SUM_RULE_TOLERANCE,
                "{label}: the spin sum rules deviate by {:.3e}",
                report.condensed.sum_rules.worst_deviation()
            );
            assert!(
                report.identities.maxwell_residual < SPIN_MAXWELL_TOLERANCE,
                "{label}: the charge-spin Maxwell relation is violated by {:.3e} Eh",
                report.identities.maxwell_residual
            );
            assert!(
                report.identities.kernel_asymmetry < 1.0e-12,
                "{label}: the band-space kernel G is not symmetric ({:.3e} Eh); it is built \
                 column by column and never symmetrised, so this is a real assembly statement",
                report.identities.kernel_asymmetry
            );
            assert!(
                report.identities.hessian_asymmetry < 1.0e-12,
                "{label}: H is not symmetric ({:.3e})",
                report.identities.hessian_asymmetry
            );
            assert!(
                report.identities.constraint_residual < 1.0e-12,
                "{label}: theory (18.14)'s two constraints close only to {:.3e}; H does not \
                 invert S",
                report.identities.constraint_residual
            );
            assert!(
                diagnostics.reference_filling_defect < REFERENCE_FILLING_TOLERANCE,
                "{label}: the rebuilt reference misses its own electron counts by {:.3e}; every \
                 constraint of (18.14) would be written against the wrong N_sigma",
                diagnostics.reference_filling_defect
            );
            assert!(report.converged, "{:?}", report.warnings);
            assert_eq!(report.provenance, Provenance::Analytic);
            // 66 and eta_NN are DIFFERENT numbers once the kernel is on: that
            // is the whole content of item 66 (theory 18.3).
            let eta_nn = report.global.hardness.expect("eta_NN");
            let eta_ss = report.global.spin_hardness.expect("eta_SS");
            assert!(
                (eta_ss - eta_nn).abs() > 1.0e-2,
                "{label}: eta_SS and eta_NN agree to {:.3e} Eh, so the spin hardness is a charge \
                 hardness wearing a spin label (theory 18.3)",
                (eta_ss - eta_nn).abs()
            );
        }
    }

    /// Gate 2 / THE FALSIFIER (theory 18.9 item 5, metallic DFPT's 17.10 gate 6 pattern).
    ///
    /// Switching the coupled kernel off is KNOWN-WRONG for a polarised
    /// reference, on purpose. The gate asserts BOTH ends:
    ///
    /// * the broken variant's value is not merely "different" but EXACTLY the
    ///   independent-particle degeneracy `eta_SS = eta_NN` of theory (18.10),
    ///   and `eta_NS` collapses to `(1/D_a - 1/D_b)/4`;
    /// * the production value is separated from it by a measurable amount.
    ///
    /// It also asserts the thing that makes a falsifier necessary at all: the
    /// sum rules and the Maxwell relation are satisfied to round-off in BOTH
    /// variants, so they cannot distinguish them. A consistently restricted
    /// variational space keeps every structural identity.
    #[test]
    fn the_kernel_free_variant_collapses_the_spin_hardness_onto_the_charge_hardness() {
        let calculator = calculator();
        let options = smeared_options(20000.0);
        let mut generated = calculator
            .generate_scf_state(&water_cation(), options.clone())
            .expect("smeared cation SCF");

        let coupled = spin_grand_canonical_descriptors_with(
            &mut generated,
            &options,
            SpinKernelCoupling::SelfConsistent,
        )
        .expect("coupled");
        let broken = spin_grand_canonical_descriptors_with(
            &mut generated,
            &options,
            SpinKernelCoupling::IndependentParticle,
        )
        .expect("independent particle");

        let coupled_ss = coupled.global.spin_hardness.expect("eta_SS");
        let coupled_nn = coupled.global.hardness.expect("eta_NN");
        let broken_ss = broken.global.spin_hardness.expect("eta_SS");
        let broken_nn = broken.global.hardness.expect("eta_NN");
        let degeneracy_coupled = (coupled_ss - coupled_nn).abs();
        let degeneracy_broken = (broken_ss - broken_nn).abs();
        let separation = (coupled_ss - broken_ss).abs();
        eprintln!(
            "finite-temperature conceptual-DFT descriptors spin FALSIFIER (H2O+, kT {:.4e}): eta_SS coupled {coupled_ss:.9e} / broken \
             {broken_ss:.9e} (separation {separation:.3e}); eta_SS-eta_NN coupled \
             {degeneracy_coupled:.3e} / broken {degeneracy_broken:.3e}; eta_NS coupled {:?} / \
             broken {:?}; sum-rule worst coupled {:.3e} / broken {:.3e}; maxwell coupled {:.3e} \
             / broken {:.3e}",
            options.resolved_electronic_kt(),
            coupled.global.charge_spin_coupling,
            broken.global.charge_spin_coupling,
            coupled.condensed.sum_rules.worst_deviation(),
            broken.condensed.sum_rules.worst_deviation(),
            coupled.identities.maxwell_residual,
            broken.identities.maxwell_residual,
        );

        // The broken variant's KNOWN value: the independent-particle
        // degeneracy of (18.10), reached exactly because G is identically zero.
        assert!(
            degeneracy_broken < 1.0e-12,
            "with the kernel off eta_SS must equal eta_NN (theory 18.10); measured {degeneracy_broken:.3e}"
        );
        let SpinConceptualRoute::GrandCanonical(diagnostics) = broken.route else {
            panic!("route");
        };
        let closed_form = 0.25 * (1.0 / diagnostics.dos_alpha + 1.0 / diagnostics.dos_beta);
        assert!(
            (broken_nn - closed_form).abs() <= 1.0e-12 * closed_form.abs(),
            "the kernel-free eta_NN must be (1/D_a + 1/D_b)/4 = {closed_form:.9e}, got {broken_nn:.9e}"
        );
        assert_eq!(
            diagnostics.kernel_max_abs, 0.0,
            "the falsifier switch must zero G outright, not merely damp it"
        );

        // The production value MOVES, and by how much is asserted.
        assert!(
            degeneracy_coupled > 1.0e-1,
            "the coupled eta_SS - eta_NN is {degeneracy_coupled:.3e}: the fixture is not \
             polarised enough for gates 1-4 to mean anything"
        );
        assert!(
            separation > 1.0e-2,
            "switching the spin-response kernel off moved eta_SS by only {separation:.3e} Eh; \
             the gates cannot falsify a wrong occupation channel"
        );

        // What the falsifier exists BECAUSE OF: the identities survive both.
        for (name, report) in [("coupled", &coupled), ("broken", &broken)] {
            assert!(
                report.condensed.sum_rules.worst_deviation() < SPIN_FUKUI_SUM_RULE_TOLERANCE
                    && report.identities.maxwell_residual < SPIN_MAXWELL_TOLERANCE,
                "{name}: the structural identities are supposed to survive the switch — if this \
                 fires, the switch is doing more than dropping the kernel"
            );
        }
    }

    /// Gate 3 (theory 18.9 item 4): the kernel-free spin `eta_NN` is the
    /// shipped restricted charge route's `eta = 1/D_F`, on a closed shell.
    ///
    /// Two independently written code paths — `grand_canonical.rs`'s single
    /// `f_max = 2` channel and this file's pair of `f_max = 1` channels — meet
    /// at an exact identity, `1/D_F = (1/D_a + 1/D_b)/4` with `D_F = 2 D_a`.
    ///
    /// The same fixture pins the closed-shell zeros: with `G = 0` the two
    /// channels are bitwise identical, so `mu_S` and `eta_NS` come out
    /// EXACTLY zero and the report says the fixture proves nothing.
    #[test]
    fn the_independent_particle_spin_route_reproduces_the_restricted_charge_route() {
        let calculator = calculator();
        let options = smeared_options(20000.0);
        let mut generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("smeared water SCF");
        let charge = super::super::grand_canonical_descriptors(&generated, &options)
            .expect("restricted charge route");
        let spin = spin_grand_canonical_descriptors_with(
            &mut generated,
            &options,
            SpinKernelCoupling::IndependentParticle,
        )
        .expect("independent-particle spin route");
        let spin_nn = spin.global.hardness.expect("eta_NN");
        eprintln!(
            "finite-temperature conceptual-DFT descriptors spin route 1 vs charge route 1 (water, closed shell): charge eta {:.12e}, \
             spin eta_NN(IP) {spin_nn:.12e}, relative {:.3e}; mu_S {:e}, eta_NS {:?}",
            charge.global.hardness,
            (spin_nn - charge.global.hardness).abs() / charge.global.hardness.abs(),
            spin.global.spin_chemical_potential,
            spin.global.charge_spin_coupling
        );
        assert!(
            (spin_nn - charge.global.hardness).abs() <= 1.0e-12 * charge.global.hardness.abs(),
            "the kernel-free spin eta_NN must BE the restricted charge route's 1/D_F"
        );
        // Exactly zero, not "small": the two channels are the same matrices.
        assert_eq!(spin.global.spin_chemical_potential, 0.0);
        assert_eq!(spin.global.charge_spin_coupling, Some(0.0));
        assert!(!spin.open_shell);
        assert!(
            spin.warnings
                .iter()
                .any(|line| line.contains("CLOSED SHELL")),
            "a closed-shell reference must SAY that nothing here distinguishes a correct spin \
             channel from a broken one: {:?}",
            spin.warnings
        );
    }

    /// Gate 6 (theory 18.9 item 6): the 2x2 susceptance against a
    /// Richardson-arbitrated central difference in `mu`.
    ///
    /// # Why the finite difference is in `mu` and not in `N` or `M`
    ///
    /// The crate has no fractional-electron SCF, so `N` and `M` live on an
    /// integer lattice and admit no step to halve: a Richardson ratio in them
    /// is NOT CONSTRUCTIBLE, and the honest thing is to say so rather than
    /// pass off a single unit-step difference as an arbitrated one. `mu` is
    /// the conjugate variable and `S = dN/dmu` is the inverse of the requested
    /// `dmu/dN = H`, so the gate constrains the same object. The integer-step
    /// differences stay as the design §15(a) cross gate
    /// (`spin_finite_difference_descriptors`), never deleted.
    ///
    /// The reference is the NONLINEAR frozen-orbital self-consistency:
    /// refill with the true Fermi function at the levels the EXACT AO kernel
    /// produces. It uses no part of the production path — not `G`, not the
    /// linearisation, not the dense solve, not the 2x2 inverse — so a
    /// transposed MO projection or a swapped channel in the `G` assembly shows
    /// up here.
    ///
    /// **Measured (H2O+ at kT = 6.3336e-2 Eh):** worst
    /// |FD - analytic| over the four `S` entries at
    /// h = 4e-3 / 2e-3 / 1e-3 / 5e-4 is
    /// 7.483e-5 / 1.871e-5 / 4.678e-6 / 1.169e-6, i.e. ratios
    /// 4.000 / 4.000 / 4.002 — clean second order, and the residual is the
    /// truncation and not a disagreement.
    #[test]
    fn the_susceptance_matches_a_richardson_arbitrated_finite_difference_in_mu() {
        let calculator = calculator();
        let options = smeared_options(20000.0);
        let mut generated = calculator
            .generate_scf_state(&water_cation(), options.clone())
            .expect("scf");
        let kt = options.resolved_electronic_kt();
        let reference = SpinReferenceState::from_state(&generated, kt).expect("reference");
        let system = SpinOccupationSystem::build(
            &mut generated,
            &options,
            &reference,
            kt,
            SpinKernelCoupling::SelfConsistent,
        )
        .expect("occupation system");
        let analytic = system.diagnostics.susceptance;
        let scale = analytic
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |a, &b| a.max(b.abs()));
        assert!(
            scale > 1.0e-2,
            "the susceptance is flat ({scale:.3e}); a finite difference against zero proves nothing"
        );

        let steps = [4.0e-3_f64, 2.0e-3, 1.0e-3, 5.0e-4];
        let mut deviations = Vec::with_capacity(steps.len());
        for &step in &steps {
            let mut worst = 0.0_f64;
            for channel in 0..2 {
                let mut shifted = |sign: f64| {
                    let mut mu = reference.mu;
                    mu[channel] += sign * step;
                    nonlinear_electron_counts(&mut generated, &options, &reference, kt, mu, 0.25)
                        .expect("the nonlinear occupation reference must converge")
                };
                let plus = shifted(1.0);
                let minus = shifted(-1.0);
                for spin in 0..2 {
                    let fd = (plus[spin] - minus[spin]) / (2.0 * step);
                    worst = worst.max((fd - analytic[spin][channel]).abs());
                }
            }
            deviations.push(worst);
        }
        let ratios: Vec<f64> = deviations
            .windows(2)
            .map(|pair| pair[0] / pair[1])
            .collect();
        eprintln!(
            "finite-temperature conceptual-DFT descriptors spin Richardson (H2O+, S = dN/dmu): steps {steps:?} deviations {:?} ratios {:?}",
            deviations
                .iter()
                .map(|value| format!("{value:.4e}"))
                .collect::<Vec<_>>(),
            ratios
                .iter()
                .map(|value| format!("{value:.4}"))
                .collect::<Vec<_>>()
        );
        assert!(
            deviations[0] > 1.0e-6,
            "the coarsest step already agrees to {:.3e}: the ladder has no signal to arbitrate",
            deviations[0]
        );
        for (index, &ratio) in ratios.iter().enumerate() {
            assert!(
                (3.5..=4.5).contains(&ratio),
                "design §15(b): the step-halved Richardson ratio {index} is {ratio:.4}, outside \
                 [3.5, 4.5], so the comparison is REJECTED rather than reported as agreement \
                 (deviations {deviations:?})"
            );
        }
    }

    /// Gate 7 (theory 18.9 item 7): as `kT` falls the condensed vectors
    /// approach the frozen-orbital ones MONOTONICALLY — while the hardnesses
    /// DIVERGE, which is why the limit gate is on the vectors alone.
    ///
    /// For H2O+ the lowest accepted rung tests a gapped alpha channel with
    /// excited electron and hole populations below `1e-10`. The spin Fukui
    /// response needs their balance even though the total occupation already
    /// meets the compatible SCF's absolute particle tolerance.
    #[test]
    fn the_kt_to_zero_limit_approaches_the_frozen_orbital_vectors_while_the_hardness_diverges() {
        let calculator = calculator();
        let molecule = water_cation();
        let cold = calculator
            .generate_scf_state(&molecule, cold_options())
            .expect("cold SCF");
        let frozen =
            spin_frozen_orbital_descriptors(&cold, &cold_options()).expect("frozen-orbital route");
        assert!(frozen.open_shell);

        let mut previous_deviation = f64::INFINITY;
        let mut previous_hardness = 0.0_f64;
        for kelvin in [40000.0_f64, 20000.0, 10000.0, 6000.0] {
            let hot = smeared_options(kelvin);
            let mut state = calculator
                .generate_scf_state(&molecule, hot.clone())
                .expect("hot SCF");
            let report =
                spin_grand_canonical_descriptors(&mut state, &hot).expect("grand-canonical spin");
            let deviation = report
                .condensed
                .magnetization_fukui
                .iter()
                .zip(frozen.condensed.magnetization_fukui.iter())
                .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
            let hardness = report.global.spin_hardness.expect("eta_SS");
            eprintln!(
                "finite-temperature conceptual-DFT descriptors spin kT to 0 ladder {kelvin:.0} K: max|dm/dM - FO| {deviation:.4e}, \
                 eta_SS {hardness:.4e}"
            );
            assert!(
                deviation < previous_deviation,
                "the kT -> 0 approach is not monotone at {kelvin} K: {deviation:.4e} against \
                 {previous_deviation:.4e}"
            );
            assert!(
                hardness > previous_hardness,
                "eta_SS must DIVERGE as kT falls on a gapped channel (theory 18.8), got \
                 {hardness:.4e} after {previous_hardness:.4e}"
            );
            previous_deviation = deviation;
            previous_hardness = hardness;
        }
        // The limit is approached, never reached: at finite kT they differ.
        assert!(
            previous_deviation > 1.0e-4,
            "the coldest rung already agrees to {previous_deviation:.3e}; the gate would be \
             measuring nothing"
        );
    }

    /// Gate 5 / theory 18.10 item 1's FINGERPRINT: on a closed shell the
    /// frozen-orbital spin route's `eta_NN` is the shipped charge route's
    /// `eta = eps_LUMO - eps_HOMO`, and its `drho/dN` is that route's `f0`.
    ///
    /// The first draft of theory 18.8 carried the smooth `(18.6)` algebra with
    /// `H_ss = g_s` and produced `g/2` here — half the shipped number. The
    /// resolution is that at `kT = 0` there is no `H` to put in (18.6): `A` has
    /// a KINK, whose second difference scales as `1/h` and not `1/h^2`, so
    /// every quantity is a unit-step difference of the frozen-orbital `A`.
    /// **This gate is what pins the surviving `1/2` of (18.28)-(18.29) against
    /// the `1/4` of (18.30).**
    #[test]
    fn the_frozen_orbital_spin_route_reproduces_the_charge_hardness_on_a_closed_shell() {
        let calculator = calculator();
        let options = cold_options();
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("cold water SCF");
        let charge =
            super::super::frozen_orbital_descriptors(&generated, &options).expect("charge route 3");
        let spin = spin_frozen_orbital_descriptors(&generated, &options).expect("spin route 3");
        let spin_nn = spin.global.hardness.expect("eta_NN");
        eprintln!(
            "finite-temperature conceptual-DFT descriptors spin route 3 (water, closed shell): charge eta {:.12e}, spin eta_NN \
             {spin_nn:.12e}, eta_SS {:?}, eta_NS {:?}, sums {:?}",
            charge.global.hardness,
            spin.global.spin_hardness,
            spin.global.charge_spin_coupling,
            spin.condensed.sum_rules
        );
        assert!(
            (spin_nn - charge.global.hardness).abs() <= 1.0e-14 * charge.global.hardness.abs(),
            "eta_NN at kT -> 0 must be the frontier gap (theory 18.28), not half of it"
        );
        assert_eq!(spin.global.spin_hardness, Some(spin_nn));
        assert_eq!(spin.global.charge_spin_coupling, Some(0.0));
        assert_eq!(spin.global.charge_spin_coupling_transpose, None);
        // The condensed vectors are the charge route's f0, exactly.
        for (mine, theirs) in spin
            .condensed
            .charge_fukui
            .iter()
            .zip(charge.condensed.f_zero.iter())
        {
            assert!((mine - theirs).abs() < 1.0e-14, "{mine} vs {theirs}");
        }
        // The independent-particle degeneracies of (18.31) are EXACT here.
        assert_eq!(spin.condensed.independent_particle_degeneracy(), 0.0);
        assert_eq!(spin.condensed.mixed_degeneracy(), 0.0);
        assert!(spin.condensed.sum_rules.worst_deviation() < SPIN_FUKUI_SUM_RULE_TOLERANCE);

        // And on the OPEN shell the coupling is resolvably nonzero.
        let open = calculator
            .generate_scf_state(&water_cation(), options.clone())
            .expect("cold cation SCF");
        let open_spin =
            spin_frozen_orbital_descriptors(&open, &options).expect("open-shell spin route 3");
        eprintln!(
            "finite-temperature conceptual-DFT descriptors spin route 3 (H2O+): route {:?} mu_S {:.6e} eta_NS {:?} spin-Fukui scale {:.3e}",
            open_spin.route,
            open_spin.global.spin_chemical_potential,
            open_spin.global.charge_spin_coupling,
            open_spin.condensed.spin_fukui_scale()
        );
        assert!(open_spin.open_shell);
        assert!(
            open_spin.global.charge_spin_coupling.expect("eta_NS").abs() > 1.0e-3,
            "the open-shell eta_NS is (g_a - g_b)/4 and must be resolvable"
        );
        assert!(open_spin.condensed.spin_fukui_scale() > 1.0e-2);
        assert!(open_spin.route.approximates_finite_difference());
    }

    /// Gate 4 (design §15(a)): the integer `(N, M)` lattice route, kept as the
    /// cross gate the analytic route must never replace.
    ///
    /// The four sum rules of (18.26) are the interesting part: each corner is
    /// a SEPARATE SCF in its own charge-dependent q-vSZP basis, so the sums
    /// are `[(N+1)+(N+1)-(N-1)-(N-1)]/4` measured across four different
    /// metrics and nothing forces them but the exactness of `Tr(PS) = N` in
    /// each.
    #[test]
    fn the_finite_difference_spin_route_closes_its_four_sum_rules_on_the_integer_lattice() {
        let calculator = calculator();
        let options = cold_options();
        let report = spin_finite_difference_descriptors(&calculator, &water_cation(), &options)
            .expect("finite-difference spin route");
        eprintln!(
            "finite-temperature conceptual-DFT descriptors spin route 2 (H2O+): route {:?} mu_N {:.6e} mu_S {:.6e} eta_SS {:?} eta_NS \
             {:?} sums {:?} worst {:.3e} converged {} {:?}",
            report.route,
            report.global.chemical_potential,
            report.global.spin_chemical_potential,
            report.global.spin_hardness,
            report.global.charge_spin_coupling,
            report.condensed.sum_rules,
            report.condensed.sum_rules.worst_deviation(),
            report.converged,
            report.provenance
        );
        eprintln!(
            "   dm/dN {:?}\n   dm/dM {:?}",
            report.condensed.spin_fukui, report.condensed.magnetization_fukui
        );
        assert!(report.open_shell);
        assert!(
            matches!(
                report.route,
                SpinConceptualRoute::FiniteDifference {
                    spin_step: 2.0,
                    charge_step: 1.0,
                    ..
                }
            ),
            "{:?}",
            report.route
        );
        // eta_NN is ABSENT, not contaminated: the lattice has no dN step at
        // fixed M (theory 18.7).
        assert_eq!(report.global.hardness, None);
        assert!(
            matches!(report.provenance, Provenance::FiniteDifference { .. })
                || matches!(report.provenance, Provenance::Unconverged { .. }),
            "a difference of converged SCFs is a FINITE DIFFERENCE by definition: {:?}",
            report.provenance
        );
        assert!(
            report.condensed.sum_rules.worst_deviation() < SPIN_FUKUI_SUM_RULE_TOLERANCE,
            "the integer-lattice sum rules deviate by {:.3e}",
            report.condensed.sum_rules.worst_deviation()
        );
        assert!(
            report.condensed.spin_fukui_scale() > 1.0e-3,
            "the finite-difference spin Fukui function is flat ({:.3e})",
            report.condensed.spin_fukui_scale()
        );
        assert!(
            report.global.charge_spin_coupling.expect("eta_NS").abs() > 1.0e-3,
            "eta_NS from the mixed stencil must be resolvable"
        );
    }

    /// The two refusals, by name and with a real stage.
    #[test]
    fn the_integer_path_and_a_periodic_cell_are_refused_by_name() {
        let calculator = calculator();
        let mut options = cold_options();
        options.scf.electronic_kt = Some(0.0);
        let mut generated = calculator
            .generate_scf_state(&water_cation(), options.clone())
            .expect("cold SCF");
        let error = spin_grand_canonical_descriptors(&mut generated, &options)
            .expect_err("kT = 0 has no occupation response");
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error:?}");
        assert!(error.to_string().contains("strictly positive"), "{error}");

        let atoms = vec![Atom {
            atomic_number: 3,
            position: [0.0, 0.0, 0.0],
        }];
        let lattice =
            crate::periodic::Lattice::new([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]])
                .expect("lattice");
        let periodic = Molecule::new(atoms, 0)
            .expect("molecule")
            .with_cell(lattice);
        let error = spin_finite_difference_descriptors(&calculator, &periodic, &cold_options())
            .expect_err("PBC must be refused");
        match error {
            GxtbError::NotImplemented { stage, .. } => {
                assert!(
                    stage.starts_with("finite-temperature conceptual-DFT descriptors"),
                    "stage was {stage:?}"
                )
            }
            other => panic!("expected NotImplemented, got {other:?}"),
        }
    }
}
