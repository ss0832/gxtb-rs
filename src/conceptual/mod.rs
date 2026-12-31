// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
#![forbid(unsafe_code)]
//! Finite-temperature conceptual-DFT descriptors (design §16.2): the conceptual-DFT descriptors — property-list items
//! 51–59, in the three routes that can produce them.
//!
//! Global: the chemical potential `μ` (51), the electronegativity `χ = −μ`
//! (52), the chemical hardness `η` (53), the softness `S = 1/η` (54), the
//! electrophilicity index `ω = μ²/(2η)` (55), and the vertical ionisation
//! potential / electron affinity where a route actually computed them.
//! Local: the condensed Fukui functions `f⁺`, `f⁻`, `f⁰` (56), the dual
//! descriptor `Δf = f⁺ − f⁻` (57's charge half) and the local softness
//! `s_A = S·f_A` (58/59).
//!
//! # The three routes are DIFFERENT OBJECTS and are never blended
//!
//! This is the design point the module is built around. A conceptual-DFT
//! number is meaningless without the derivative it came from, and the three
//! derivatives below are not approximations of one another in any uniform
//! sense — they are three different limits. The route therefore lives in the
//! RESULT TYPE ([`ConceptualRoute`]) where a caller must read it, never as a
//! hidden default, and no code path mixes numbers from two of them.
//!
//! 1. [`grand_canonical::grand_canonical_descriptors`] — the analytic,
//!    finite-temperature route, and the reason this module can exist now.
//!    At `kT > 0` the chemical potential IS the SCF's own Fermi level and
//!    `∂/∂N = (1/D_F)·∂/∂μ` with `D_F = Σ_n Θ_n`,
//!    `Θ_n = −∂f/∂ε|_{ε_n}` (theory §17.4, (17.8), (17.10)). The condensed
//!    Fukui function is the `Θ`-weighted band population and
//!    `η = ∂μ/∂N = 1/D_F` at the independent-particle level.
//!    [`Provenance::Analytic`].
//! 2. [`finite_difference::finite_difference_descriptors`] — three separate
//!    converged SCFs at `N`, `N−1` and `N+1`. This is a FINITE DIFFERENCE by
//!    definition and carries [`Provenance::FiniteDifference`]; it is the one
//!    place in this crate where that provenance is production output rather
//!    than a cross gate, and design §15(e) admits it precisely because the
//!    quantity being defined (`E(N±1)`) has no closed form.
//! 3. [`frozen_orbital::frozen_orbital_descriptors`] — the Koopmans /
//!    frozen-orbital approximation from the HOMO and LUMO. Cheapest, and an
//!    APPROXIMATION to route 2 rather than the same number:
//!    [`ConceptualRoute::approximates_finite_difference`] says so from the
//!    result type.
//!
//! # Population scheme
//!
//! The condensation is MULLIKEN, through the crate's own
//! [`crate::scf::mulliken_shell_populations`] and the state's shell→atom map.
//! Every condensed index in this module inherits that choice. A Hirshfeld or
//! an iterative-Hirshfeld condensation is a DIFFERENT NUMBER, not a better
//! one: the atomic partition is a convention, the sum rule `Σ_A f_A = 1` holds
//! for any partition of unity, and comparing a Mulliken `f_A` with a Hirshfeld
//! `f_A` from the literature is comparing two definitions.
//!
//! # One metric, everywhere (design §16.2b)
//!
//! Every route here contracts a density with the SCF's OWN overlap
//! (`ElectronicState::overlap`, which carries `overlap_diagonal_shift`), and
//! the MO coefficients are the eigenvectors of that same generalised problem.
//! That is what makes `Σ_A q_A^{(n)} = [CᵀSC]_nn = 1` exact rather than
//! approximate, and it is why [`FukuiSumRules`] is a MEASUREMENT of metric
//! consistency and not a normalisation.
//!
//! # The spin channel is a SEPARATE report, deliberately
//!
//! Items 57's spin half, 65 the spin chemical potential, 66 the spin hardness
//! and 67 the charge–spin coupling live in [`spin`] and return their own
//! [`spin::SpinConceptualReport`]. They are NOT fields of
//! [`ConceptualDftReport`], because `η_SS` and `η` are different second
//! derivatives (`∂²A/∂M²|_N` against the Parr–Pearson `∂²A/∂N_α²`) and a
//! single struct carrying both under one `hardness` name is how a spin
//! hardness ends up read as a charge one. Theory §18 has the derivation and
//! §18.10 the two convention corrections the implementation forced.
//!
//! # What is NOT here
//!
//! Periodic states are refused by `refuse_periodic`: a condensed Fukui
//! function per cell needs the k-resolved occupation response, which is a
//! different track.

pub mod finite_difference;
pub mod frozen_orbital;
pub mod grand_canonical;
pub mod spin;

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;

pub use finite_difference::{ChargeStepOptions, finite_difference_descriptors};
pub use frozen_orbital::frozen_orbital_descriptors;
pub use grand_canonical::grand_canonical_descriptors;
pub use spin::{
    SpinConceptualReport, SpinConceptualRoute, SpinConceptualRouteRequest, SpinKernelCoupling,
    spin_conceptual_report,
};

/// Smallest `|η|` (Eh) at which `S = 1/η` and `ω = μ²/(2η)` are reported.
///
/// Below it the two derived quantities are withheld
/// ([`CondensedFukui::local_softness`] and [`GlobalDescriptors::softness`]
/// become `None`) and a warning names the measured `η`, rather than the
/// division being performed and an infinity travelling downstream.
///
/// **The number is set from measurement, not from taste.** The three routes'
/// hardness on water (`data/water.xyz`, tightened SCF): grand
/// canonical at `kT = 6.3336e-2 Eh` `η = 5.611781 Eh` (`= 1/D_F` with
/// `D_F = 1.781966e-1`); frozen orbital `η = 7.906390e-1 Eh` (the frontier
/// gap); finite difference over `N±1` `η = 1.010352 Eh`. The smallest is
/// `7.9e-1`, so `1e-9` sits nine decades below anything a real fixture
/// produces.
///
/// It can therefore fire on only two things, both real: a genuinely
/// degenerate frontier pair (route 3, where `η` IS the gap) and an `IP` that
/// fails to exceed the `EA` (route 2, a concave three-point energy curve).
/// Route 1 cannot realistically reach it, because theory (17.11) bounds every
/// `Θ_n` by `f_max/(4 kT)`, so `η = 1/D_F ≥ 4kT/(f_max · n_bands)` — reaching
/// `1e-9 Eh` on a six-band fixture would need `kT ≈ 3e-9 Eh`, four decades
/// colder than where the route already refuses on
/// [`crate::response::solver::FERMI_DOS_FLOOR`].
pub const HARDNESS_FLOOR: f64 = 1.0e-9;

/// Largest deviation from `Σ_A f_A = 1` a report may show before it warns and
/// sets `converged = false`.
///
/// This is NOT imposed — no route normalises its Fukui vector. It is measured
/// and reported ([`FukuiSumRules`]), and the bound is a floating-point bound
/// on the accumulations behind it, sized from what the routes actually
/// deliver.
///
/// **Measured on water (`data/water.xyz`, tightened SCF):** route
/// 1 `6.7e-16`, route 2 `1.8e-15`, route 3 `4.4e-16`. All three are at
/// rounding because the sum rule is EXACT in the SCF's own metric — routes 1
/// and 3 through `Σ_A q_A^{(n)} = [CᵀSC]_nn = 1`, and route 2 through
/// `Σ_A p_A = Tr(PS) = Σ_n f_n = N` for a density built from eigenvectors of
/// that same `S`. The `overlap_diagonal_shift` leak of design §16.2b does NOT
/// appear here, and that is worth stating: it is a leak between the RAW
/// moment metric and the shifted one, and this module never touches the raw
/// metric. Route 2's residual is `N·ε_mach` from differencing two electron
/// counts of size ~8, so it grows only linearly with the system.
/// `1e-10` leaves five decades over the worst measurement while still
/// catching a normalisation error at the `1e-8` level.
pub const FUKUI_SUM_RULE_TOLERANCE: f64 = 1.0e-10;

/// Largest residual the algebraic identities of a report
/// ([`ConceptualIdentities`]) may show before it warns.
///
/// `S·η = 1`, `ω = μ²/(2η)`, `f⁰ = (f⁺+f⁻)/2` and `Δf = f⁺ − f⁻` are exact
/// relations between numbers this module returns, so the residual is pure
/// rounding. Measured worst over the three routes on water:
/// `2.2e-16` (route 1's `Δf`; routes 2 and 3 return exactly `0.0`, since
/// their `f⁰` and `Δf` come from population differences that are the same
/// floating-point expression rearranged). `1e-12` is a rounding bound on
/// quantities of order one, not a physics tolerance.
pub const CONCEPTUAL_IDENTITY_TOLERANCE: f64 = 1.0e-12;

/// WHICH derivative produced a [`ConceptualDftReport`], with the data that
/// derivative needed.
///
/// A caller must be able to tell a grand-canonical `η` from a Koopmans gap
/// from an `IP − EA`; they are three different numbers and only the first is
/// `∂²A/∂N²` of the state in front of it. This enum is how, and it is a field
/// of the report rather than an argument the caller has to remember passing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConceptualRoute {
    /// Route 1: analytic, at the electronic temperature the SCF converged at
    /// (theory §17). `μ` is the Fermi level, `η = 1/D_F`.
    GrandCanonical {
        /// The electronic temperature (Hartree) the descriptors belong to.
        electronic_kt: f64,
        /// `D_F = Σ_n Θ_nn` (1/Eh), summed over EVERY band — the smeared
        /// density of states at the Fermi level, and `S` itself.
        fermi_dos: f64,
        /// `D_F⁺`, the part of `D_F` above `μ` — the normalisation of `f⁺`.
        fermi_dos_above: f64,
        /// `D_F⁻`, the part below `μ` — the normalisation of `f⁻`.
        fermi_dos_below: f64,
        /// How many bands are neither full nor empty at
        /// [`crate::response::solver::OCCUPATION_RESOLUTION`]
        /// ([`crate::hessian::metallic::MolecularSmearedState::partial`]).
        /// Zero means the state is gapped at this `kT`.
        partial_bands: usize,
    },
    /// Route 2: three converged SCFs, differenced in the electron count.
    FiniteDifference {
        /// The step in electrons (always `1.0`: `N±1` are the only integer
        /// electron counts an SCF of this crate can converge).
        electron_step: f64,
        /// Spin multiplicity the `N−1` (cation) SCF ran at.
        cation_multiplicity: u8,
        /// Spin multiplicity the `N+1` (anion) SCF ran at.
        anion_multiplicity: u8,
    },
    /// Route 3: Koopmans, from the converged spectrum alone.
    FrozenOrbital {
        /// Index of the HOMO in the ascending spectrum.
        homo: usize,
        /// Index of the LUMO.
        lumo: usize,
        /// `ε_LUMO − ε_HOMO` (Eh), which IS `η` on this route.
        frontier_gap: f64,
    },
}

impl ConceptualRoute {
    /// `true` for the one route that is an APPROXIMATION to another route in
    /// this module rather than a derivative in its own right.
    ///
    /// The frozen-orbital descriptors are Koopmans' theorem applied to
    /// [`ConceptualRoute::FiniteDifference`]'s `IP` and `EA`: they neglect
    /// orbital relaxation in the ion entirely. The grand-canonical route is
    /// NOT an approximation to either — it is the exact `∂/∂N` of the Mermin
    /// free energy at the temperature it names, and it converges to the
    /// frozen-orbital descriptors as `kT → 0` on a gapped state precisely
    /// BECAUSE both are frozen-orbital objects in that limit.
    pub fn approximates_finite_difference(&self) -> bool {
        matches!(self, Self::FrozenOrbital { .. })
    }

    /// A short label for reports and warnings.
    pub fn label(&self) -> &'static str {
        match self {
            Self::GrandCanonical { .. } => "grand-canonical (finite temperature)",
            Self::FiniteDifference { .. } => "finite difference over N",
            Self::FrozenOrbital { .. } => "frozen-orbital (Koopmans)",
        }
    }
}

/// Which route [`conceptual_dft_report`] should take. The route is a CHOICE
/// the caller makes, never a default this module picks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConceptualRouteRequest {
    /// Route 1 (needs `kT > 0`).
    GrandCanonical,
    /// Route 2 (runs two extra SCFs).
    FiniteDifference(ChargeStepOptions),
    /// Route 3.
    FrozenOrbital,
}

/// Items 51–55: the global descriptors.
///
/// ATOMIC UNITS: `μ`, `χ`, `η`, `IP`, `EA` and `ω` in Hartree, `S` in `1/Eh`.
///
/// # The convention, stated because there are two in the literature
///
/// `η := ∂²/∂N²` of the energy functional — the SECOND derivative, so
/// `η = IP − EA` on route 2 and `η = ε_LUMO − ε_HOMO` on route 3. The other
/// common convention halves both. `S := 1/η` and `ω := μ²/(2η)` follow that
/// choice; a reader comparing with a source that uses `η/2` will find every
/// hardness twice as large here and every softness half as large. All three
/// routes use the SAME convention, which is what makes them comparable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalDescriptors {
    /// Item 51: `μ = ∂A/∂N` (Eh).
    pub chemical_potential: f64,
    /// Item 52: `χ = −μ` (Eh).
    pub electronegativity: f64,
    /// Item 53: `η = ∂²A/∂N²` (Eh), in the un-halved convention above.
    pub hardness: f64,
    /// Item 54: `S = 1/η` (1/Eh). `None` when `|η| < `[`HARDNESS_FLOOR`] —
    /// reported as absent rather than divided.
    pub softness: Option<f64>,
    /// Item 55: `ω = μ²/(2η)` (Eh). `None` on the same condition.
    pub electrophilicity: Option<f64>,
    /// The VERTICAL ionisation potential (Eh), and ONLY where the route
    /// actually computed one: route 2 (`E(N−1) − E(N)` of two converged
    /// SCFs) and route 3 (`−ε_HOMO`, Koopmans). `None` on route 1, which
    /// differentiates at fixed `T` and never forms an integer-electron
    /// energy difference — reporting `χ + η/2` there would be inventing a
    /// number the route did not compute.
    pub ionisation_potential: Option<f64>,
    /// The VERTICAL electron affinity (Eh), under the same rule.
    pub electron_affinity: Option<f64>,
}

/// The measured `Σ_A f_A` of each condensed Fukui vector.
///
/// Every entry is a MEASUREMENT. No route normalises: a route that had to
/// divide by its own sum would report `1` here whatever it computed, and the
/// sum rule would stop being evidence of anything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FukuiSumRules {
    /// `Σ_A f⁺_A`, which must be `1`.
    pub plus: f64,
    /// `Σ_A f⁻_A`, which must be `1`.
    pub minus: f64,
    /// `Σ_A f⁰_A`, which must be `1`.
    pub zero: f64,
    /// `Σ_A Δf_A`, which must be `0`.
    pub dual: f64,
    /// `Σ_A f_A` of the grand-canonical total (`∂ρ/∂N` itself); `None` off
    /// route 1.
    pub total: Option<f64>,
}

impl FukuiSumRules {
    /// The worst deviation from the value each sum is required to take.
    pub fn worst_deviation(&self) -> f64 {
        let mut worst = (self.plus - 1.0)
            .abs()
            .max((self.minus - 1.0).abs())
            .max((self.zero - 1.0).abs())
            .max(self.dual.abs());
        if let Some(total) = self.total {
            worst = worst.max((total - 1.0).abs());
        }
        worst
    }
}

/// `s_A = S · f_A` (1/Eh), item 58/59 — one vector per Fukui variant.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalSoftness {
    /// `S · f⁺_A`.
    pub plus: Vec<f64>,
    /// `S · f⁻_A`.
    pub minus: Vec<f64>,
    /// `S · f⁰_A`.
    pub zero: Vec<f64>,
}

/// Item 56/57/58/59: the condensed (per-atom) local descriptors.
///
/// Every vector has one entry per atom, in the molecule's own atom order, and
/// is DIMENSIONLESS except [`Self::local_softness`].
#[derive(Clone, Debug, PartialEq)]
pub struct CondensedFukui {
    /// `f⁺_A` — the electron-ACCEPTING Fukui function (nucleophilic attack).
    pub f_plus: Vec<f64>,
    /// `f⁻_A` — the electron-DONATING Fukui function (electrophilic attack).
    pub f_minus: Vec<f64>,
    /// `f⁰_A` — the radical Fukui function. Computed by each route through a
    /// path INDEPENDENT of `f_plus`/`f_minus` (a separate condensation of a
    /// separately assembled density, or the two-sided population difference),
    /// so [`ConceptualIdentities::f_zero_average`] is a real check on the
    /// condensation and the atom map rather than a restatement.
    pub f_zero: Vec<f64>,
    /// `Δf_A = f⁺_A − f⁻_A`, the dual descriptor. Positive where the site
    /// prefers to accept, negative where it prefers to donate. Also computed
    /// independently.
    pub dual: Vec<f64>,
    /// Route 1 only: the TRUE grand-canonical `∂ρ/∂N` condensed, which is the
    /// `D_F`-weighted mean of `f⁺` and `f⁻` and NOT their arithmetic mean.
    ///
    /// It is carried separately because the two are different objects, and
    /// how different depends on how lopsided the Fermi-level DOS is: the
    /// physical `∂ρ/∂N` sits near the heavier side while `f⁰` sits exactly
    /// between the two. Water at `kT = 6.3336e-2 Eh` is nearly symmetric
    /// (`D_F⁺/D_F⁻ = 0.9996`) and the two agree to `6.676e-5` —
    /// small, but four decades above the `1e-9` scale one would call
    /// identical, and it grows with the asymmetry. `f⁰` is the conventional
    /// radical descriptor; this is the derivative.
    pub total: Option<Vec<f64>>,
    /// `s_A = S·f_A`. `None` when `S` is (see [`HARDNESS_FLOOR`]).
    pub local_softness: Option<LocalSoftness>,
    /// The MEASURED sum rules.
    pub sum_rules: FukuiSumRules,
}

impl CondensedFukui {
    /// Number of atoms.
    pub fn atom_count(&self) -> usize {
        self.f_plus.len()
    }

    /// `max_A |Δf_A|` — the scale of the dual descriptor. A gate that asserts
    /// something about `Δf` must first assert this is resolvable, or zeros
    /// would satisfy it.
    pub fn dual_scale(&self) -> f64 {
        self.dual.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    /// `max_A f_A − min_A f_A` over `f⁺` — the SPREAD of the acceptor Fukui
    /// function. `Σ_A f_A = 1` is satisfied by a single atom carrying
    /// everything AND by a uniform `1/N_at`; the spread is what says the
    /// vector distinguishes sites at all.
    pub fn acceptor_spread(&self) -> f64 {
        spread(&self.f_plus)
    }

    /// [`Self::acceptor_spread`] for `f⁻`.
    pub fn donor_spread(&self) -> f64 {
        spread(&self.f_minus)
    }
}

fn spread(values: &[f64]) -> f64 {
    let max = values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let min = values.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    if values.is_empty() { 0.0 } else { max - min }
}

/// The measured residuals of the algebraic relations between the returned
/// numbers.
///
/// These are stored rather than asserted because a library returns its
/// diagnostics; the gates assert on these fields. They are exact identities,
/// so every entry is rounding — which is exactly why a NON-zero one means a
/// structural mistake (a mis-indexed atom, a normalised `f⁰`, a hardness
/// convention that drifted between two lines) and not a physics disagreement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConceptualIdentities {
    /// `|S·η − 1|`, or `0` when `S` was withheld.
    pub softness_reciprocal: f64,
    /// `|ω − ½·μ²·S|` against the report's own softness, or `0` when `ω` and
    /// `S` were withheld. NOT `|ω − μ²/(2η)|`: that subtracted the expression
    /// `ω` is defined by and was identically `+0.0`.
    pub electrophilicity: f64,
    /// `max_A |f⁰_A − (f⁺_A + f⁻_A)/2|`.
    pub f_zero_average: f64,
    /// `max_A |Δf_A − (f⁺_A − f⁻_A)|`.
    pub dual_difference: f64,
    /// [`FukuiSumRules::worst_deviation`].
    pub fukui_sum_worst: f64,
    /// `|χ + μ|`. A SLOT check: `χ ≡ −μ` is a definition, so this can only
    /// catch the two values landing in the wrong fields, never a wrong `μ`.
    pub electronegativity: f64,
}

impl ConceptualIdentities {
    /// Measure every identity on an ASSEMBLED report's own fields.
    ///
    /// What each leg can catch, stated so the next reader does not have to
    /// re-derive it (a review, which found two legs
    /// identically `+0.0`):
    ///
    /// - `softness_reciprocal = |S·η − 1|` — a reciprocal round trip. Real
    ///   but tiny: 1 ULP, measured `1.110e-16` worst over a 40 000-point
    ///   `(μ, η)` sweep. It catches `S` built from a DIFFERENT `η` than the
    ///   one reported, not a rounding error.
    /// - `electrophilicity = |ω − ½·μ²·S|` — `ω` against the report's own
    ///   SOFTNESS rather than against `μ²/(2η)`. The old form subtracted the
    ///   byte-identical expression `ω` had just been bound to, so it was
    ///   `a − a ≡ +0.0` for every input. Multiplying by the stored reciprocal
    ///   is a different factorization AND routes through a different stored
    ///   field, so a `ω`/`S` pair that disagrees about `η` now shows up.
    /// - `electronegativity = |χ + μ|` — a SLOT check, not a numerical
    ///   identity: `χ ≡ −μ` is a definition, so this can only catch the two
    ///   values landing in the wrong fields of [`GlobalDescriptors`]. It is
    ///   documented as that rather than counted as physics.
    /// - `f_zero_average`, `dual_difference` — the two legs that carry real
    ///   route content: `f⁰` and `Δf` as the route produced them, against the
    ///   combinations of `f⁺`/`f⁻` they are supposed to be.
    pub(crate) fn measure(global: &GlobalDescriptors, condensed: &CondensedFukui) -> Self {
        let mut f_zero_average = 0.0_f64;
        let mut dual_difference = 0.0_f64;
        for atom in 0..condensed.f_plus.len() {
            let mean = 0.5 * (condensed.f_plus[atom] + condensed.f_minus[atom]);
            f_zero_average = f_zero_average.max((condensed.f_zero[atom] - mean).abs());
            let difference = condensed.f_plus[atom] - condensed.f_minus[atom];
            dual_difference = dual_difference.max((condensed.dual[atom] - difference).abs());
        }
        Self {
            softness_reciprocal: match global.softness {
                Some(s) => (s * global.hardness - 1.0).abs(),
                None => 0.0,
            },
            electrophilicity: match (global.electrophilicity, global.softness) {
                (Some(omega), Some(s)) => {
                    let mu = global.chemical_potential;
                    (omega - 0.5 * mu * mu * s).abs()
                }
                // `ω` and `S` are withheld together (both are gated on the
                // same hardness floor), so this arm means "withheld".
                _ => 0.0,
            },
            f_zero_average,
            dual_difference,
            fukui_sum_worst: condensed.sum_rules.worst_deviation(),
            electronegativity: (global.electronegativity + global.chemical_potential).abs(),
        }
    }

    /// The worst of the exact identities — NOT including the sum rule, which
    /// has its own, looser bound ([`FUKUI_SUM_RULE_TOLERANCE`]) because it
    /// carries the basis metric leak of design §16.2b.
    pub fn worst_exact(&self) -> f64 {
        self.softness_reciprocal
            .max(self.electrophilicity)
            .max(self.f_zero_average)
            .max(self.dual_difference)
            .max(self.electronegativity)
    }
}

/// Finite-temperature conceptual-DFT descriptors: everything one route computed, with the route it came from.
#[derive(Clone, Debug)]
pub struct ConceptualDftReport {
    /// WHICH derivative these numbers are. Read this first.
    pub route: ConceptualRoute,
    /// Items 51–55.
    pub global: GlobalDescriptors,
    /// Items 56–59.
    pub condensed: CondensedFukui,
    /// The measured identity residuals.
    pub identities: ConceptualIdentities,
    /// The electron count of the reference (neutral) state.
    pub electron_count: f64,
    /// `true` when every SCF behind the report converged AND every exact
    /// identity and the sum rule landed inside their bounds.
    pub converged: bool,
    /// [`Provenance::Analytic`] for routes 1 and 3 on a converged state,
    /// [`Provenance::FiniteDifference`] for route 2 (by definition — it IS a
    /// finite difference), and [`Provenance::Unconverged`] whenever an SCF
    /// behind the report did not converge. `converged = false` together with
    /// `Provenance::Analytic` is unrepresentable (design §2.2).
    pub provenance: Provenance,
    /// Non-fatal observations, from the RETURNED measurements above.
    pub warnings: Vec<String>,
}

impl ConceptualDftReport {
    /// Number of atoms the condensed descriptors run over.
    pub fn atom_count(&self) -> usize {
        self.condensed.atom_count()
    }
}

// ---------------------------------------------------------------------------
// The single entry point
// ---------------------------------------------------------------------------

/// Finite-temperature conceptual-DFT descriptors: run `route` on `molecule` and return its descriptors.
///
/// The reference SCF is run with `options` exactly as given, so the
/// electronic temperature the grand-canonical route reads is the one the
/// caller asked for and not one this function chose.
///
/// ```no_run
/// use gxtb_rs::conceptual::{
///     ConceptualRouteRequest, FUKUI_SUM_RULE_TOLERANCE, conceptual_dft_report,
/// };
/// use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
///
/// let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
/// let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)?;
/// let report = conceptual_dft_report(
///     &calculator,
///     &molecule,
///     &GeneratedScfOptions::default(),
///     ConceptualRouteRequest::FrozenOrbital,
/// )?;
/// // The sum rule is MEASURED, never imposed — read it, do not assume it.
/// assert!(report.condensed.sum_rules.worst_deviation() < FUKUI_SUM_RULE_TOLERANCE);
/// assert!(matches!(report.route, gxtb_rs::conceptual::ConceptualRoute::FrozenOrbital { .. }));
/// # Ok::<(), gxtb_rs::GxtbError>(())
/// ```
///
/// # Errors
/// Whatever the chosen route refuses: see
/// [`grand_canonical::grand_canonical_descriptors`],
/// [`finite_difference::finite_difference_descriptors`] and
/// [`frozen_orbital::frozen_orbital_descriptors`].
pub fn conceptual_dft_report(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    route: ConceptualRouteRequest,
) -> Result<ConceptualDftReport> {
    let options = &crate::nn::path::fitted(options, molecule)?;
    match route {
        ConceptualRouteRequest::FiniteDifference(steps) => {
            finite_difference_descriptors(calculator, molecule, options, steps)
        }
        ConceptualRouteRequest::GrandCanonical => {
            let generated = calculator.generate_scf_state(molecule, options.clone())?;
            grand_canonical_descriptors(&generated, options)
        }
        ConceptualRouteRequest::FrozenOrbital => {
            let generated = calculator.generate_scf_state(molecule, options.clone())?;
            frozen_orbital_descriptors(&generated, options)
        }
    }
}

/// Items 57 (spin half), 65, 66 and 67: the SPIN-channel conceptual
/// descriptors of a converged, Fermi-smeared state.
///
/// **This used to be a typed deferral and is now the real thing** (theory
/// §18): the spin chemical potential `μ_S = ∂A/∂M`, the spin hardness
/// `η_SS = ∂²A/∂M²`, the charge–spin coupling `η_NS = ∂²A/∂N∂M` and the two
/// spin Fukui objects come from the 2×2 constrained occupation response, whose
/// kernel is the coupled UHF kernel design §9.1's collinear spin response
/// already uses.
///
/// This entry point is the GRAND-CANONICAL route; the finite-difference and
/// frozen-orbital spin routes are [`spin::spin_finite_difference_descriptors`]
/// and [`spin::spin_frozen_orbital_descriptors`], and
/// [`spin::spin_conceptual_report`] dispatches between all three. The result
/// is a [`spin::SpinConceptualReport`] and NOT a [`ConceptualDftReport`],
/// because `μ_S`, `η_SS` and `η_NS` are different objects from `μ`, `η` and
/// the charge Fukui functions and putting them in the same struct is exactly
/// the "charge hardness wearing the wrong label" this seam existed to prevent.
///
/// # Errors
/// See [`spin::spin_grand_canonical_descriptors_with`].
pub fn spin_conceptual_descriptors(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<spin::SpinConceptualReport> {
    spin::spin_grand_canonical_descriptors(generated, options)
}

// ---------------------------------------------------------------------------
// Shared machinery
// ---------------------------------------------------------------------------

/// Refuse a PERIODIC state.
///
/// The condensed Fukui function of a crystal is `∂ρ/∂N` per cell, which needs
/// the k-resolved occupation response and a definition of "adding one
/// electron" to an infinite system (the compensating background). Neither is
/// this track's, and a molecular route silently applied to a Γ-only supercell
/// would return a plausible per-atom vector that means something else.
///
/// # Errors
/// [`GxtbError::NotImplemented`] naming the PBC property stage.
pub(crate) fn refuse_periodic(molecule: &Molecule, route: &str) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the {route} conceptual-DFT descriptors for a PERIODIC state: `∂ρ/∂N` per cell \
                 needs the k-resolved occupation response and a compensating-background \
                 convention for the added electron, neither of which the molecular route carries"
            ),
            stage: "finite-temperature conceptual-DFT descriptors (design §18, the PBC property tracks)".to_string(),
        });
    }
    Ok(())
}

/// The Mulliken atom partition of one converged state: the overlap the SCF
/// diagonalised against, plus the AO→shell→atom maps.
///
/// Built once per state so that every condensation in a route goes through
/// the SAME metric and the same maps — design §16.2b's "use ONE metric" rule,
/// which is what makes `Σ_A q_A^{(n)} = 1` exact.
pub(crate) struct AtomPartition<'a> {
    overlap: &'a Matrix,
    ao_shell: &'a [usize],
    shell_atoms: &'a [usize],
    atoms: usize,
}

impl<'a> AtomPartition<'a> {
    /// Read the partition out of a converged state.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] when the state carries no overlap or no
    /// AO→shell map, i.e. when it did not come from a completed SCF.
    pub(crate) fn from_state(generated: &'a GeneratedScfState) -> Result<Self> {
        let overlap = generated.electronic_state.overlap.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "conceptual descriptors: the state carries no overlap matrix".to_string(),
            )
        })?;
        let ao_shell = generated
            .electronic_state
            .h0_ao_shell
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "conceptual descriptors: the state carries no AO-to-shell map".to_string(),
                )
            })?;
        Ok(Self {
            overlap,
            ao_shell,
            shell_atoms: &generated.shell_atoms,
            atoms: generated.atomic_charges.len(),
        })
    }

    /// The overlap this partition contracts with — the SCF's own `S`.
    pub(crate) fn overlap(&self) -> &Matrix {
        self.overlap
    }

    /// The Mulliken gross population of `density` on each atom,
    /// `p_A = Σ_{μ∈A} Σ_ν P_μν S_μν`.
    ///
    /// The AO→shell→atom route is the crate's own
    /// ([`crate::scf::mulliken_shell_populations`] plus the state's
    /// `shell_atoms`), so a condensed descriptor and a Mulliken charge from
    /// the same state are partitions of the same numbers.
    ///
    /// # Errors
    /// [`GxtbError::DimensionMismatch`] when `density` does not match the
    /// overlap, or when a shell index falls outside the atom range.
    pub(crate) fn condense(&self, density: &Matrix) -> Result<Vec<f64>> {
        let shell = crate::scf::mulliken_shell_populations(
            density,
            self.overlap,
            self.ao_shell,
            self.shell_atoms.len(),
        )?;
        let mut per_atom = vec![0.0_f64; self.atoms];
        for (index, &atom) in self.shell_atoms.iter().enumerate() {
            if atom >= self.atoms {
                return Err(GxtbError::DimensionMismatch {
                    context: "conceptual descriptors: shell-to-atom map".to_string(),
                    expected: format!("atom index < {}", self.atoms),
                    actual: format!("shell {index} maps to atom {atom}"),
                });
            }
            per_atom[atom] += shell[index];
        }
        Ok(per_atom)
    }
}

/// `P = Σ_n w_n C_n C_nᵀ` for the MO coefficient matrix `C` (`nao × nmo`).
///
/// The one place a band-resolved density is built in this module, so the
/// column convention (column `n` belongs to `energies[n]`) is written once.
///
/// # Errors
/// [`GxtbError::DimensionMismatch`] when `weights` is not one entry per
/// column of `coefficients`.
pub(crate) fn weighted_band_density(coefficients: &Matrix, weights: &[f64]) -> Result<Matrix> {
    if weights.len() != coefficients.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "conceptual descriptors: band weights".to_string(),
            expected: format!("{} weights", coefficients.ncols()),
            actual: format!("{} weights", weights.len()),
        });
    }
    let nao = coefficients.nrows();
    let mut density = Matrix::zeros(nao, nao);
    for (band, &weight) in weights.iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        for row in 0..nao {
            let left = weight * coefficients[(row, band)];
            if left == 0.0 {
                continue;
            }
            for column in 0..nao {
                density[(row, column)] += left * coefficients[(column, band)];
            }
        }
    }
    Ok(density)
}

/// Whether the SCF (or SCFs) behind a state converged, with the residual and
/// cycle count [`Provenance::from_convergence`] wants.
///
/// `Provenance::Unconverged`'s `residual` is documented for a CPSCF solve
/// (`‖r‖_g/‖b‖_g`); an SCF has no such number, so what is reported here is
/// the WORST of the SCF's own convergence measures at the last cycle —
/// `|ΔE|`, the density RMS and the residual RMS.
///
/// Two things about that were found by measuring rather than reasoning
/// (water capped at one cycle):
///
/// * taking `residual_rms` ALONE gives exactly `0.0` on the first cycle, so
///   an unconverged report would have carried a residual of zero — which
///   reads as "converged" to anything downstream that looks at the number
///   instead of the variant;
/// * `energy_delta` is `f64::INFINITY` on the first cycle by construction
///   (`scf::run_scf` has no previous energy to subtract), and that is a
///   SENTINEL for "nothing to compare with", not a divergence. It is skipped
///   here rather than propagated, because design §2.2 case (d) makes a
///   non-finite residual a typed ERROR, and the descriptors themselves are
///   perfectly finite.
///
/// With both corrections the one-cycle water fixture reports
/// `residual = 5.549e-1` (the density RMS), which reads as unconverged to a
/// consumer looking at the number and not only at the variant.
///
/// On an unrestricted state both channels' verdict is required: a converged
/// α with a wandering β is not a converged state.
pub(crate) fn scf_convergence(generated: &GeneratedScfState) -> (bool, f64, usize) {
    fn worst(history: &[crate::scf::ScfCycleInfo]) -> f64 {
        let Some(cycle) = history.last() else {
            return f64::NAN;
        };
        [cycle.energy_delta, cycle.density_rms, cycle.residual_rms]
            .into_iter()
            .map(f64::abs)
            .filter(|value| value.is_finite())
            .fold(f64::NEG_INFINITY, f64::max)
    }
    match generated.unrestricted_scf.as_ref() {
        Some(unrestricted) => (
            generated.scc_converged && unrestricted.converged,
            worst(&unrestricted.history),
            unrestricted.cycles,
        ),
        None => (
            generated.scc_converged && generated.scf.converged,
            worst(&generated.scf.history),
            generated.scf.cycles,
        ),
    }
}

/// What one route produced, before the shared algebra and the measurements
/// are attached.
///
/// The three routes differ in physics and agree in bookkeeping; this struct
/// is the boundary. `f_zero` and `dual` are supplied by the route through a
/// path independent of `f_plus`/`f_minus` (see [`CondensedFukui::f_zero`]),
/// which is what makes [`finish`]'s identity residuals informative.
pub(crate) struct RouteOutput {
    pub(crate) route: ConceptualRoute,
    pub(crate) chemical_potential: f64,
    pub(crate) hardness: f64,
    pub(crate) ionisation_potential: Option<f64>,
    pub(crate) electron_affinity: Option<f64>,
    pub(crate) f_plus: Vec<f64>,
    pub(crate) f_minus: Vec<f64>,
    pub(crate) f_zero: Vec<f64>,
    pub(crate) dual: Vec<f64>,
    pub(crate) total: Option<Vec<f64>>,
    pub(crate) electron_count: f64,
    pub(crate) converged: bool,
    pub(crate) provenance: Provenance,
    pub(crate) warnings: Vec<String>,
}

/// Attach the shared algebra (`χ`, `S`, `ω`, `s_A`) and MEASURE every
/// identity, turning a route's output into the report.
///
/// Nothing here is imposed: `S` and `ω` are computed from `η`, and the
/// identities that relate them are then measured on the ASSEMBLED report by
/// [`ConceptualIdentities::measure`], which says leg by leg what each one can
/// and cannot catch. They are NOT independent re-derivations — the earlier
/// wording claimed that, and two of the five legs were in fact `a − a`.
/// `Σ_A f_A` is measured and never normalised.
pub(crate) fn finish(output: RouteOutput) -> Result<ConceptualDftReport> {
    let RouteOutput {
        route,
        chemical_potential,
        hardness,
        ionisation_potential,
        electron_affinity,
        f_plus,
        f_minus,
        f_zero,
        dual,
        total,
        electron_count,
        converged,
        provenance,
        mut warnings,
    } = output;

    let atoms = f_plus.len();
    for (label, vector) in [("f-", &f_minus), ("f0", &f_zero), ("dual", &dual)] {
        if vector.len() != atoms {
            return Err(GxtbError::DimensionMismatch {
                context: format!("conceptual descriptors: condensed {label}"),
                expected: format!("{atoms} atoms"),
                actual: format!("{} atoms", vector.len()),
            });
        }
    }
    if let Some(total) = total.as_ref()
        && total.len() != atoms
    {
        return Err(GxtbError::DimensionMismatch {
            context: "conceptual descriptors: condensed total Fukui".to_string(),
            expected: format!("{atoms} atoms"),
            actual: format!("{} atoms", total.len()),
        });
    }

    let electronegativity = -chemical_potential;
    let resolvable = hardness.is_finite() && hardness.abs() >= HARDNESS_FLOOR;
    if !resolvable {
        warnings.push(format!(
            "the {} hardness is {hardness:.6e} Eh, below the {HARDNESS_FLOOR:.1e} floor: the \
             softness S = 1/η and the electrophilicity ω = μ²/(2η) are WITHHELD rather than \
             divided, and the local softness with them",
            route.label()
        ));
    }
    let softness = resolvable.then(|| 1.0 / hardness);
    let electrophilicity =
        resolvable.then(|| chemical_potential * chemical_potential / (2.0 * hardness));

    let local_softness = softness.map(|s| LocalSoftness {
        plus: f_plus.iter().map(|value| s * value).collect(),
        minus: f_minus.iter().map(|value| s * value).collect(),
        zero: f_zero.iter().map(|value| s * value).collect(),
    });

    let sum_rules = FukuiSumRules {
        plus: f_plus.iter().sum(),
        minus: f_minus.iter().sum(),
        zero: f_zero.iter().sum(),
        dual: dual.iter().sum(),
        total: total.as_ref().map(|values| values.iter().sum()),
    };

    let global = GlobalDescriptors {
        chemical_potential,
        electronegativity,
        hardness,
        softness,
        electrophilicity,
        ionisation_potential,
        electron_affinity,
    };
    let condensed = CondensedFukui {
        f_plus,
        f_minus,
        f_zero,
        dual,
        total,
        local_softness,
        sum_rules,
    };
    // MEASURED ON THE ASSEMBLED REPORT, not on the local variables the report
    // is about to be built from. Reading the locals made two of the five legs
    // identically `+0.0` for EVERY input — `(−μ) + μ` and `ω − μ²/(2η)` with
    // `ω` bound to that very expression — which a 40 000-point (μ, η) sweep
    // confirmed bit-exactly (a review). See
    // [`ConceptualIdentities::measure`] for what each leg can now catch.
    let identities = ConceptualIdentities::measure(&global, &condensed);

    let exact = identities.worst_exact();
    if !(exact <= CONCEPTUAL_IDENTITY_TOLERANCE) {
        warnings.push(format!(
            "a conceptual-DFT algebraic identity residual is {exact:.3e}, above \
             {CONCEPTUAL_IDENTITY_TOLERANCE:.1e} ({identities:?}); the returned descriptors are \
             not consistent with one another"
        ));
    }
    let sum_worst = identities.fukui_sum_worst;
    if !(sum_worst <= FUKUI_SUM_RULE_TOLERANCE) {
        warnings.push(format!(
            "the Fukui sum rule Σ_A f_A = 1 is violated by {sum_worst:.3e}, above \
             {FUKUI_SUM_RULE_TOLERANCE:.1e} ({:?}); the vectors are REPORTED as \
             computed and NOT normalised",
            condensed.sum_rules
        ));
    }

    Ok(ConceptualDftReport {
        route,
        global,
        condensed,
        identities,
        electron_count,
        converged: converged
            && exact <= CONCEPTUAL_IDENTITY_TOLERANCE
            && sum_worst <= FUKUI_SUM_RULE_TOLERANCE,
        provenance,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn consistent_descriptors() -> (GlobalDescriptors, CondensedFukui) {
        let mu = -0.31;
        let eta = 0.47;
        let s = 1.0 / eta;
        let global = GlobalDescriptors {
            chemical_potential: mu,
            electronegativity: -mu,
            hardness: eta,
            softness: Some(s),
            electrophilicity: Some(mu * mu / (2.0 * eta)),
            ionisation_potential: Some(0.5),
            electron_affinity: Some(0.03),
        };
        let f_plus = vec![0.6, 0.4];
        let f_minus = vec![0.3, 0.7];
        let f_zero: Vec<f64> = f_plus
            .iter()
            .zip(&f_minus)
            .map(|(p, m)| 0.5 * (p + m))
            .collect();
        let dual: Vec<f64> = f_plus.iter().zip(&f_minus).map(|(p, m)| p - m).collect();
        let sum_rules = FukuiSumRules {
            plus: f_plus.iter().sum(),
            minus: f_minus.iter().sum(),
            zero: f_zero.iter().sum(),
            dual: dual.iter().sum(),
            total: None,
        };
        let condensed = CondensedFukui {
            f_plus,
            f_minus,
            f_zero,
            dual,
            total: None,
            local_softness: None,
            sum_rules,
        };
        (global, condensed)
    }

    /// NON-VACUITY of [`ConceptualIdentities::worst_exact`] (compliance audit
    ///).
    ///
    /// Before this, `electronegativity` and `electrophilicity` were computed
    /// from the same local variables the report was about to be built from,
    /// which made both `a − a`: a 40 000-point `(μ, η)` sweep measured both
    /// legs bit-exactly `0e0` at EVERY sample, so the whole check could not
    /// distinguish a correct report from an arbitrary one. This test
    /// perturbs each stored field in turn and requires the residual to see
    /// it — if a leg ever goes back to reading its own definition, this fails.
    #[test]
    fn every_identity_leg_responds_to_a_perturbation_of_the_field_it_relates() {
        let (global, condensed) = consistent_descriptors();
        let baseline = ConceptualIdentities::measure(&global, &condensed);
        assert!(
            baseline.worst_exact() <= CONCEPTUAL_IDENTITY_TOLERANCE,
            "the consistent fixture is not consistent: {baseline:?}"
        );

        // A perturbation far above the tolerance but far below any physical
        // scale: every leg must resolve it, or it is not measuring anything.
        const NUDGE: f64 = 1.0e-9;

        let mut moved = global;
        moved.electrophilicity = Some(global.electrophilicity.expect("omega") + NUDGE);
        let after = ConceptualIdentities::measure(&moved, &condensed);
        assert!(
            after.electrophilicity >= 0.5 * NUDGE,
            "omega moved by {NUDGE:e} and the electrophilicity leg reported \
             {:e} — it is not reading omega",
            after.electrophilicity
        );

        let mut moved = global;
        moved.softness = Some(global.softness.expect("S") + NUDGE);
        let after = ConceptualIdentities::measure(&moved, &condensed);
        assert!(
            after.softness_reciprocal >= 0.5 * NUDGE * global.hardness,
            "S moved by {NUDGE:e} and the reciprocal leg reported {:e}",
            after.softness_reciprocal
        );
        assert!(
            after.electrophilicity >= 0.1 * NUDGE * global.chemical_potential.powi(2),
            "S moved and the electrophilicity leg did not notice ({:e}): it is \
             not cross-checking omega against the stored softness",
            after.electrophilicity
        );

        let mut moved = global;
        moved.electronegativity += NUDGE;
        let after = ConceptualIdentities::measure(&moved, &condensed);
        assert!(
            after.electronegativity >= 0.5 * NUDGE,
            "chi moved by {NUDGE:e} and the leg reported {:e}",
            after.electronegativity
        );

        let mut moved = condensed.clone();
        moved.f_zero[1] += NUDGE;
        let after = ConceptualIdentities::measure(&global, &moved);
        assert!(
            after.f_zero_average >= 0.5 * NUDGE,
            "f0 moved by {NUDGE:e} and the leg reported {:e}",
            after.f_zero_average
        );

        let mut moved = condensed.clone();
        moved.dual[0] += NUDGE;
        let after = ConceptualIdentities::measure(&global, &moved);
        assert!(
            after.dual_difference >= 0.5 * NUDGE,
            "the dual descriptor moved by {NUDGE:e} and the leg reported {:e}",
            after.dual_difference
        );
    }

    #[test]
    fn the_band_density_is_the_outer_product_of_its_column() {
        // C = [[1, 0], [2, 3]]; band 1 alone, weight 5.
        let coefficients = Matrix::from_vec(2, 2, vec![1.0, 0.0, 2.0, 3.0]).expect("matrix");
        let density = weighted_band_density(&coefficients, &[0.0, 5.0]).expect("density");
        // column 1 is (0, 3)ᵀ, so P = 5 · (0,3)ᵀ(0,3) = [[0,0],[0,45]].
        assert_eq!(density[(0, 0)], 0.0);
        assert_eq!(density[(0, 1)], 0.0);
        assert_eq!(density[(1, 0)], 0.0);
        assert_eq!(density[(1, 1)], 45.0);
    }

    #[test]
    fn the_band_weight_count_is_checked() {
        let coefficients = Matrix::zeros(2, 2);
        let error = weighted_band_density(&coefficients, &[1.0]).expect_err("must refuse");
        assert!(matches!(error, GxtbError::DimensionMismatch { .. }));
    }

    /// The spin channel is no longer a deferral: the seam that used to refuse
    /// now dispatches to the grand-canonical spin route, and the SPIN report
    /// is a DIFFERENT TYPE from the charge one.
    ///
    /// The type-level statement is what this gate pins. `η_SS` and the charge
    /// `η` are different second derivatives (theory §18.10 item 2), and the
    /// only structural defence against reading one as the other is that they
    /// never share a struct field.
    #[test]
    fn the_spin_channel_is_its_own_report_type_and_not_a_charge_field() {
        fn assert_spin_report(
            _: fn(
                &mut GeneratedScfState,
                &GeneratedScfOptions,
            ) -> Result<spin::SpinConceptualReport>,
        ) {
        }
        assert_spin_report(spin_conceptual_descriptors);
        // The charge report has no spin fields to be confused with: this is
        // the field list, and a future addition of a `spin_hardness` here
        // fails to compile against this destructuring.
        let GlobalDescriptors {
            chemical_potential: _,
            electronegativity: _,
            hardness: _,
            softness: _,
            electrophilicity: _,
            ionisation_potential: _,
            electron_affinity: _,
        } = GlobalDescriptors {
            chemical_potential: 0.0,
            electronegativity: 0.0,
            hardness: 1.0,
            softness: None,
            electrophilicity: None,
            ionisation_potential: None,
            electron_affinity: None,
        };
    }

    /// `Σ f = 1` is satisfied by a single atom carrying everything and by a
    /// uniform vector; the spread accessors are what a gate uses to say the
    /// descriptor distinguishes sites at all.
    #[test]
    fn the_sum_rule_alone_does_not_distinguish_a_uniform_vector() {
        let uniform = vec![0.25_f64; 4];
        let concentrated = {
            let mut values = vec![0.0_f64; 4];
            values[2] = 1.0;
            values
        };
        assert!((uniform.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((concentrated.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert_eq!(spread(&uniform), 0.0);
        assert_eq!(spread(&concentrated), 1.0);
    }
}
