// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The FREQUENCY-DEPENDENT second hyperpolarizability
//! `gamma(-omega_sigma; omega_1, omega_2, omega_3)` — the static tensor,
//! third-harmonic generation, the optical Kerr effect and dc-Kerr as ONE
//! object at four sets of arguments (theory §24, design §13 row `gamma`,
//! §10 dynamic polarizability).
//!
//! # Accuracy: the signed legs (signed dynamic-response legs)
//!
//! Measured, not assumed. The dc-Kerr oracle (GATE 8) compares
//! `gamma(-w; w, 0, 0)` against the second field difference of the analytic
//! `alpha(w)` — an object outside this assembly. Until signed dynamic-response legs the
//! two agreed to 1.7e-6 relative at `w = 0` and drifted apart as `w^2` above
//! it (1.8e-4 at `w = 0.01` Eh, 7.3e-4 at 0.02, 2.9e-3 at 0.04, on water):
//! every leg entered the assembly as the CONTRACTED pair variable
//! `Z = (X + Y)/2`, which is even in `w` (theory §24.9). Theory §24.10
//! derives which objects take the SIGNED response instead — the kernel
//! arguments and the first-order Fock stay `Z`, every bilinear rotation
//! product takes the ket `X = Z + D` and the bra `Y = Z - D`
//! (`D = w Delta^-1 Z`), and every second-order pair carries its odd sector —
//! and the gap now sits at the static floor at every frequency of the ladder
//! (numbers on GATE 8).
//!
//! Reached from the CLI as `--gamma [--gamma-process
//! static|thg|kerr|dc-kerr] [--gamma-omega W] [--gamma-damping G]`, from
//! Python as `gxtb_native.second_hyperpolarizability(..., process=, omega=,
//! damping=)` and from ASE as `GxTB.get_second_hyperpolarizability`. Every
//! surface reports the arguments in the standard
//! `gamma(-omega_sigma; omega_1, omega_2, omega_3)` notation with the numbers
//! substituted ([`GammaFrequencies::label`]), so the four processes are
//! visibly one object rather than four features that share code.
//!
//! # What changes against the static assembly, and what does not
//!
//! Nothing in the `2n+2` term table of theory §6 changes. Every frozen
//! operator and every kernel (`K`, `g`, `h`) is a derivative of the
//! TIME-INDEPENDENT energy functional and does not know about a frequency.
//! The frequency enters ONLY through which response object is substituted
//! (theory §24.1), and each object carries the frequency it oscillates at:
//!
//! ```text
//!   legs      a = (alpha, -omega_sigma), b = (beta, w1), c = (gamma, w2), d = (delta, w3)
//!   first order   U^x  at  w_x^2
//!   second order  U^(xy)  at  (w_x + w_y)^2
//! ```
//!
//! with the SUM RULE `omega_sigma = w1 + w2 + w3`, so the four leg
//! frequencies sum to zero. Both are ASSERTED by
//! [`GammaFrequencies::validate`], never assumed.
//!
//! # The pairing identity
//!
//! §6.3 pairs the six second-order objects as `(ab)|(cd)`, `(ac)|(bd)`,
//! `(ad)|(bc)`. For a pairing to be one frequency-consistent object its two
//! members must carry the SAME frequency, and the sum rule is exactly why
//! they do: `w_a + w_b = -omega_sigma + w1 = -(w2 + w3) = -(w_c + w_d)`.
//! The three equalities are asserted (theory §24.3).
//!
//! # The SOLVE is even in the frequency; the leg is not
//!
//! The contracted pair equation `[(A+B) - w^2 (A-B)^{-1}] Z = -V` that
//! `crate::response::dynamic_polarizability` solves sees `w` only as `w^2`,
//! so `Z` at `-w` is the SAME object as `Z` at `+w`, and the twelve
//! `(slot, axis)` legs cost one solve per (|w| GROUP, axis). What the
//! assembly consumes is not `Z` alone: the other Casida row gives the odd
//! half `D = w Delta^-1 Z` in closed form, and each slot carries it with its
//! own SIGN (theory §24.10). Second-order pairs are therefore deduplicated on
//! the SIGNED leg frequencies, not on `|w_i + w_j|`.
//!
//! `w = 0` SKIPS the shift term and every odd term rather than adding exact
//! zeros, so the static arguments reproduce
//! `response::second_hyperpolarizability` BIT-IDENTICALLY — an identity
//! gate, not a plot (theory §24.2, §24.8).
//!
//! # Resonances are measured, never regularized
//!
//! Every object is a solve of that equation, so `gamma` has a pole wherever
//! ANY object frequency reaches an RPA excitation. For THG the object
//! frequencies are `{w, 2w, 3w}`, giving THREE conditions `w = w_I`,
//! `w_I/2`, `w_I/3` — the three-photon one is the lowest, so a THG scan from
//! zero meets its first divergence at a THIRD of the lowest excitation. For
//! the optical Kerr effect the objects are `{w, 2w, 0}` and there are two.
//! A request inside the near-resonant window of any of them is REFUSED by
//! name, saying which object and which condition
//! ([`DynamicHyperpolarizability::resonance_margin`] reports the distance).
//!
//! # The open shell (open-shell dynamic response, theory §24.11)
//!
//! An UNRESTRICTED converged state takes the per-spin engine of
//! `response::dynamic_open_shell`: the same frequency plan, the same pair
//! keys and the same resonance test (against the lowest UHF RPA root), with
//! every leg and every pair ONE coupled two-spin solve, each channel's odd
//! half in closed form, and `fourth_derivative` per spin block. The two
//! channels meet only in the even solves and in the kernel images of
//! symmetric densities. The static arguments are the open-shell static `γ`
//! (the quartic engine's `−Φ(F, F, F, F)`), and a `force_unrestricted`
//! singlet reproduces the restricted tensor (the closed-shell-limit gate).
//!
//! A positive damping width selects the causal complex density response with
//! partial-pivoted LU resolvents and both quadratures of the induced dipole.
//!
//! # Kleinman symmetry at finite frequency is DISPERSION, not error
//!
//! The static tensor is symmetric under all 24 index permutations. At finite
//! frequency it is symmetric only under permutations of the (index,
//! frequency) PAIRS, so permuting indices alone relates DIFFERENT components.
//! [`DynamicHyperpolarizability::kleinman_dispersion`] is therefore reported
//! as a dispersion measure that vanishes as `w -> 0`, and
//! [`DynamicHyperpolarizability::intrinsic_asymmetry`] is the residual of the
//! permutations that ARE a symmetry at these arguments — that one is a gate
//! (theory §24.6).

use std::collections::HashMap;

use super::dynamic_beta::damped;
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::assembly_2np1::{
    ASSEMBLY_2NP2, AssemblyOptions, SecondOrderPairObjects, SolveStatus, density_uu_core,
    restricted_system, scale_rows, second_order_pair_objects, to_ao, trace_ab,
};
use crate::response::assembly_2np2::{
    FourthOrderFrozen, PAIRINGS, SLOT_PAIRS, UuBlock, VariationObjects, fourth_derivative,
};
use crate::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, frequency_shift_ao, frequency_shift_scale, rpa_field_spectrum,
};
use crate::response::fourth_kernel::restricted_h_trilinear;
use crate::response::kernel::project_occ_virt;
use crate::response::perturbation::PerturbationId;
use crate::response::perturbation::Provenance;
use crate::response::polarizability::field_coupling_operators;
use crate::response::second_hyperpolarizability::analytic_second_hyperpolarizability_scope;
use crate::response::second_order::{
    FirstOrderLeg, SignedFirstOrder, SignedPair, frozen_pair_objects,
    second_order_pair_response_time_odd, signed_second_order_multiplier,
};
use crate::response::solver::{Amplitude, Density, ResponseSystem, solve};
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::restricted_g_bilinear;

/// `gamma(-omega_sigma; omega_1, omega_2, omega_3)` in the standard notation:
/// the three INPUT frequencies, with the output fixed by the sum rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GammaFrequencies {
    /// `(omega_1, omega_2, omega_3)` in Hartree.
    pub input: [f64; 3],
}

impl GammaFrequencies {
    /// Third-harmonic generation `gamma(-3w; w, w, w)`.
    #[must_use]
    pub fn third_harmonic(omega: f64) -> Self {
        Self {
            input: [omega, omega, omega],
        }
    }

    /// The optical (AC) Kerr effect `gamma(-w; w, w, -w)`.
    #[must_use]
    pub fn optical_kerr(omega: f64) -> Self {
        Self {
            input: [omega, omega, -omega],
        }
    }

    /// The dc-Kerr / electro-optical arguments `gamma(-w; w, 0, 0)` — the one
    /// set with an INDEPENDENT oracle, because its two static legs make it
    /// the second field-derivative of `alpha(w)` (theory §24.8).
    #[must_use]
    pub fn dc_kerr(omega: f64) -> Self {
        Self {
            input: [omega, 0.0, 0.0],
        }
    }

    /// All four legs static — the arguments that must reproduce
    /// `response::second_hyperpolarizability` bit for bit.
    #[must_use]
    pub fn static_limit() -> Self {
        Self { input: [0.0; 3] }
    }

    /// `omega_sigma = sum omega_i`.
    #[must_use]
    pub fn omega_sigma(&self) -> f64 {
        self.input.iter().sum()
    }

    /// The four LEG frequencies `(-omega_sigma, w1, w2, w3)`, which sum to
    /// zero by construction.
    #[must_use]
    pub fn leg_frequencies(&self) -> [f64; 4] {
        [
            -self.omega_sigma(),
            self.input[0],
            self.input[1],
            self.input[2],
        ]
    }

    /// The six pair frequencies `w_i + w_j`, indexed like
    /// [`crate::response::assembly_2np2::SLOT_PAIRS`].
    #[must_use]
    pub fn pair_frequencies(&self) -> [f64; 6] {
        let legs = self.leg_frequencies();
        let mut out = [0.0; 6];
        for (slot, ((i, j), _)) in SLOT_PAIRS.iter().enumerate() {
            out[slot] = legs[*i] + legs[*j];
        }
        out
    }

    /// [`Self::object_frequencies`] as one readable line, for a message.
    ///
    /// `{:?}` on the bare `f64`s printed `0.43800000000000006`, which reads as
    /// a precision claim about a number that is exactly three times `0.146`;
    /// the formatting is fixed here so every message quoting the object
    /// frequencies quotes them the same way.
    #[must_use]
    pub fn object_frequency_line(&self) -> String {
        self.object_frequencies()
            .iter()
            .map(|(what, w)| format!("{what} at |w| = {w:.6}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Every frequency an OBJECT of the assembly is solved at: the four legs
    /// and the six pairs, as absolute values (the equation is even).
    #[must_use]
    pub fn object_frequencies(&self) -> Vec<(String, f64)> {
        let legs = self.leg_frequencies();
        let mut out = Vec::with_capacity(10);
        for (slot, w) in legs.iter().enumerate() {
            out.push((format!("first-order leg {slot}"), w.abs()));
        }
        for (slot, w) in self.pair_frequencies().iter().enumerate() {
            let ((i, j), _) = SLOT_PAIRS[slot];
            out.push((format!("second-order pair ({i},{j})"), w.abs()));
        }
        out
    }

    fn resonance_margin(&self, omega_1: f64, window: f64, undamped: bool) -> Result<f64> {
        let mut margin = f64::INFINITY;
        for (what, w) in self.object_frequencies() {
            if w == 0.0 {
                continue;
            }
            let distance = (omega_1 - w).abs();
            margin = margin.min(distance);
            if undamped && (w >= omega_1 || omega_1 - w < window) {
                // TWO different reasons, and they must not be reported as one:
                // an object AT or ABOVE `w_I` is past the pole, while one
                // below it is merely too close. Printing the window
                // comparison for the first case stated a false inequality
                // (`9.194e-2 < 1.000e-2`) as the justification.
                let why = if w >= omega_1 {
                    format!(
                        "AT or ABOVE the lowest RPA excitation w_I = {omega_1:.6} Eh (past it by \
                         {distance:.3e})"
                    )
                } else {
                    format!(
                        "inside the near-resonant window of the lowest RPA excitation w_I = \
                         {omega_1:.6} Eh (|w - w_I| = {distance:.3e} < {:.3e})",
                        window
                    )
                };
                return Err(GxtbError::InvalidInput(format!(
                    "dynamic gamma {}: the {what} is solved at |w| = {w:.6} Eh, which is {why}. \
                     The paired operator is indefinite there, the undamped response has no \
                     absorptive part, and this formulation is not the physical answer — refusing \
                     rather than returning a large number. Theory 24.5: these arguments solve \
                     {}, so the resonance conditions are at those fractions of every excitation",
                    self.label(),
                    self.object_frequency_line()
                )));
            }
        }
        Ok(margin)
    }

    /// Every leg frequency is zero.
    #[must_use]
    pub fn is_static(&self) -> bool {
        self.leg_frequencies().iter().all(|w| *w == 0.0)
    }

    /// The conventional label, e.g. `gamma(-3w; w, w, w)` spelled with the
    /// numbers.
    #[must_use]
    pub fn label(&self) -> String {
        format!(
            "gamma(-{:.6}; {:.6}, {:.6}, {:.6})",
            self.omega_sigma(),
            self.input[0],
            self.input[1],
            self.input[2]
        )
    }

    /// ASSERT the sum rule and the three pairing-frequency equalities
    /// (theory §24.3). These are exact statements about the arguments, so
    /// they are checked rather than measured.
    ///
    /// # Errors
    /// A non-finite frequency, a broken sum rule, or a pairing whose two
    /// members carry different frequencies.
    pub fn validate(&self) -> Result<()> {
        for (index, w) in self.input.iter().enumerate() {
            if !w.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "dynamic gamma: omega_{} is {w}, which is not a frequency",
                    index + 1
                )));
            }
        }
        let legs = self.leg_frequencies();
        if !legs[0].is_finite() {
            return Err(GxtbError::InvalidInput(
                "dynamic gamma: the output (sum) frequency is outside the finite range".into(),
            ));
        }
        let pairs = self.pair_frequencies();
        for (slot, &frequency) in pairs.iter().enumerate() {
            if !frequency.is_finite() {
                let ((i, j), _) = SLOT_PAIRS[slot];
                return Err(GxtbError::InvalidInput(format!(
                    "dynamic gamma: the second-order pair ({i},{j}) frequency is outside the finite range"
                )));
            }
        }
        let sum: f64 = legs.iter().sum();
        let scale = legs.iter().fold(1.0_f64, |acc, w| acc.max(w.abs()));
        if !sum.is_finite() || sum.abs() > 1.0e-12 * scale {
            return Err(GxtbError::InvalidInput(format!(
                "dynamic gamma: the four leg frequencies {legs:?} must sum to zero (the sum \
                 rule omega_sigma = sum omega_i, theory 24.3), and they sum to {sum:.3e}"
            )));
        }
        for (p, pairing) in PAIRINGS.iter().enumerate() {
            let first = slot_pair_position(pairing[0])?;
            let second = slot_pair_position(pairing[1])?;
            let (a, b) = (pairs[first], pairs[second]);
            if (a.abs() - b.abs()).abs() > 1.0e-12 * scale.max(1.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "dynamic gamma: pairing {p} pairs a second-order object at {a:.6} with one \
                     at {b:.6}. The sum rule makes these equal in magnitude (theory 24.3); they \
                     are not, so this is not a gamma at these arguments"
                )));
            }
        }
        Ok(())
    }
}

/// The axis order a second-order object is STORED under.
///
/// When the two legs come from the SAME `|w|` group the object is symmetric
/// in its two axes, so the sorted order is canonical and the mirrored entry
/// is the same object — which is also exactly how
/// `response::second_hyperpolarizability` indexes its static tables, and is
/// therefore what makes the static arguments reproduce it bit for bit. When
/// the groups differ the two legs are different objects and the order is
/// kept.
fn canonical_axes(group_i: usize, group_j: usize, axis_i: usize, axis_j: usize) -> (usize, usize) {
    if group_i == group_j && axis_j < axis_i {
        (axis_j, axis_i)
    } else {
        (axis_i, axis_j)
    }
}

/// Position of an (ordered) slot pair in [`SLOT_PAIRS`].
fn slot_pair_position(pair: (usize, usize)) -> Result<usize> {
    SLOT_PAIRS
        .iter()
        .position(|(slots, _)| *slots == pair)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!("dynamic gamma: {pair:?} is not a slot pair"))
        })
}

/// Controls of [`dynamic_second_hyperpolarizability`].
#[derive(Clone, Debug)]
pub struct DynamicGammaOptions {
    /// Response-solver controls, shared by every solve.
    pub solver: ResponseSolverConfig,
    /// `2n+2` assembly policy (design §2.2 `allow_unconverged`).
    pub assembly: AssemblyOptions,
    /// Half-width (Eh) of the REFUSED window around every resonance
    /// condition. The undamped response has no absorptive part, so inside it
    /// the formulation is not the physical response and the answer is a
    /// refusal rather than a large number.
    pub near_resonance_window: f64,
    /// Positive adiabatic line width in Hartree per incident field.
    /// None selects the undamped off-resonant equations.
    pub damping: Option<f64>,
    /// Include the time-odd exchange kernel
    /// (`DynamicPolarizabilityOptions::time_odd_exchange`): every leg and
    /// pair solves with `(A−B) = Δ + K⁻`, the antisymmetric Focks enter the
    /// second-order equations and multipliers, and the `2n+2` table gains the
    /// odd energy's terms (`response::time_odd_exchange`). `false` (the
    /// default) keeps the real-symmetric extension `E(Sym P)`.
    pub time_odd_exchange: bool,
}

impl DynamicGammaOptions {
    /// Every check that needs only the OPTIONS, so it can run before the SCF.
    ///
    /// # Errors
    /// A solver control out of range, a non-positive or non-finite
    /// `near_resonance_window`, or an invalid damping width.
    pub fn validate(&self) -> Result<()> {
        self.solver.validate()?;
        if !(self.near_resonance_window > 0.0) || !self.near_resonance_window.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "dynamic gamma: near_resonance_window must be positive and finite, got {}",
                self.near_resonance_window
            )));
        }
        super::dynamic_beta::validate_damping(self.damping)
    }
}

impl Default for DynamicGammaOptions {
    fn default() -> Self {
        Self {
            solver: ResponseSolverConfig::default(),
            assembly: AssemblyOptions::default(),
            near_resonance_window: DynamicPolarizabilityOptions::default().near_resonance_window,
            damping: None,
            time_odd_exchange: false,
        }
    }
}

/// `gamma` at one set of arguments.
#[derive(Clone, Debug)]
pub struct DynamicHyperpolarizability {
    /// `tensor[alpha][beta][gamma][delta]` (a.u.), the index order of
    /// `gamma(-omega_sigma; omega_1, omega_2, omega_3)`.
    pub tensor: [[[[f64; 3]; 3]; 3]; 3],
    /// Absorptive tensor in atomic units for a requested positive linewidth.
    pub tensor_imaginary: Option<[[[[f64; 3]; 3]; 3]; 3]>,
    /// Adiabatic width in Hartree per incident field.
    pub damping: Option<f64>,
    /// The arguments, so a result can always say what it is.
    pub frequencies: GammaFrequencies,
    /// `omega_sigma`, reported beside the inputs it is the sum of.
    pub omega_sigma: f64,
    /// The lowest RPA excitation used for the resonance test, `None` for a
    /// fully static request (where no test is needed).
    pub lowest_excitation: Option<f64>,
    /// `min over objects |w_object| - w_I|` — how far the WORST object is
    /// from resonance. Small means the number is dispersion-dominated.
    pub resonance_margin: Option<f64>,
    /// Every response solve converged.
    pub converged: bool,
    /// Worst relative CG residual over every solve.
    pub max_cg_residual: f64,
    /// Response solves actually spent (legs + pairs, after the `|w|`-group
    /// deduplication).
    pub solve_count: usize,
    /// The residual of the FULL 24-permutation (Kleinman) symmetry. At finite
    /// frequency this is a DISPERSION measure and NOT an error (theory
    /// §24.6); it vanishes as the arguments go static.
    pub kleinman_dispersion: f64,
    /// The residual of the INPUT-leg permutations that are a symmetry at
    /// these arguments (slots 1..3, permuted WITH their frequencies). The
    /// assembly imposes these structurally, so this one is a GATE.
    pub intrinsic_asymmetry: f64,
    /// The residual of the swaps that exchange an input leg with the OUTPUT
    /// leg at the same frequency — the LOSSLESS overall permutation
    /// symmetry. Just as true of the exact undamped response, but NOT
    /// imposed by the `2n+2` assembly (slot 0 enters every pairing and the
    /// other three do not), so it is a MEASUREMENT of the assembly rather
    /// than a gate — `beta`'s `permutation_asymmetry` in the same spirit.
    /// Machine precision at static arguments and for THG; resolvable for the
    /// optical Kerr effect, where slot 0 and slot 3 both carry `-w`.
    pub overall_permutation_residual: f64,
    /// Solver and model warnings, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] when every solve converged.
    pub provenance: Provenance,
}

impl DynamicHyperpolarizability {
    /// `|gamma|` over all 81 components.
    #[must_use]
    pub fn max_abs(&self) -> f64 {
        let real = self.tensor.iter().flatten().flatten().flatten();
        if let Some(imaginary) = &self.tensor_imaginary {
            real.zip(imaginary.iter().flatten().flatten().flatten())
                .map(|(r, i)| r.hypot(*i))
                .fold(0.0, f64::max)
        } else {
            real.map(|v| v.abs()).fold(0.0, f64::max)
        }
    }

    /// The isotropic (parallel) average, same convention as the static
    /// `gamma` (`1/15` form, written out over the three orderings because the
    /// assembly does not impose index symmetry).
    #[must_use]
    pub fn isotropic_average(&self) -> f64 {
        isotropic_average(&self.tensor)
    }

    /// Absorptive part of the same tensor contraction, when damping is requested.
    #[must_use]
    pub fn isotropic_average_imaginary(&self) -> Option<f64> {
        self.tensor_imaginary.as_ref().map(isotropic_average)
    }
}

fn isotropic_average(tensor: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
    let mut sum = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            sum += tensor[a][a][b][b] + tensor[a][b][a][b] + tensor[a][b][b][a];
        }
    }
    sum / 15.0
}

/// Which `|w|` group each slot belongs to, and each slot's SIGNED frequency.
///
/// The paired first-order SOLVE is even in `w`, so it is spent once per `|w|`
/// group; the odd half `D = w Delta^-1 Z` is not, so every slot keeps its
/// sign (theory §24.10.5).
pub(crate) struct FrequencyPlan {
    /// Distinct `|leg frequency|` values, in first-appearance order.
    pub(crate) groups: Vec<f64>,
    /// Group index of each of the four slots.
    pub(crate) slot_group: [usize; 4],
    /// The signed leg frequency of each slot, `-0.0` folded onto `+0.0`.
    pub(crate) slot_frequency: [f64; 4],
}

impl FrequencyPlan {
    pub(crate) fn new(frequencies: &GammaFrequencies) -> Self {
        let legs = frequencies.leg_frequencies();
        let mut groups: Vec<f64> = Vec::new();
        let mut slot_group = [0usize; 4];
        let mut slot_frequency = [0.0_f64; 4];
        for (slot, w) in legs.iter().enumerate() {
            let magnitude = w.abs();
            let found = groups.iter().position(|&frequency| frequency == magnitude);
            slot_group[slot] = match found {
                Some(index) => index,
                None => {
                    groups.push(magnitude);
                    groups.len() - 1
                }
            };
            // `-omega_sigma` of the static arguments is `-0.0`; the sum
            // `-0.0 + 0.0` is `+0.0`, so equal frequencies get equal keys.
            slot_frequency[slot] = w + 0.0;
        }
        Self {
            groups,
            slot_group,
            slot_frequency,
        }
    }

    /// The identity of the second-order object of slots `(i, j)` along
    /// `(axis_i, axis_j)`: the two SIGNED leg frequencies, the two groups and
    /// the axes (theory §24.10.5). The axes are sorted only when both slots
    /// carry the same signed frequency — the object is symmetric under
    /// exchanging its two (axis, frequency) legs, and a `(-w, +w)` pair with
    /// its axes swapped is the `(+w, -w)` pair, whose odd half has the other
    /// sign.
    pub(crate) fn pair_key(
        &self,
        slot_i: usize,
        slot_j: usize,
        axis_i: usize,
        axis_j: usize,
    ) -> PairKey {
        let (w_i, w_j) = (self.slot_frequency[slot_i], self.slot_frequency[slot_j]);
        let (g_i, g_j) = (self.slot_group[slot_i], self.slot_group[slot_j]);
        let (a_i, a_j) = if w_i == w_j && g_i == g_j && axis_j < axis_i {
            (axis_j, axis_i)
        } else {
            (axis_i, axis_j)
        };
        (w_i.to_bits(), w_j.to_bits(), g_i, g_j, a_i, a_j)
    }

    /// The identity of the `P^{(ij)}_UU` block of slots `(i, j)`: its
    /// symmetric part `Z_i f Z_jᵀ + Z_j f Z_iᵀ − (D_i f D_jᵀ + D_j f D_iᵀ)`
    /// depends on the two groups and on the PRODUCT `w_i w_j` only, and is
    /// symmetric in its axes when the groups coincide.
    pub(crate) fn uu_key(
        &self,
        slot_i: usize,
        slot_j: usize,
        axis_i: usize,
        axis_j: usize,
    ) -> UuKey {
        let (g_i, g_j) = (self.slot_group[slot_i], self.slot_group[slot_j]);
        let (a_i, a_j) = canonical_axes(g_i, g_j, axis_i, axis_j);
        let product = self.slot_frequency[slot_i] * self.slot_frequency[slot_j] + 0.0;
        (g_i, g_j, product.to_bits(), a_i, a_j)
    }
}

/// `(w_i bits, w_j bits, group_i, group_j, axis_i, axis_j)`.
pub(crate) type PairKey = (u64, u64, usize, usize, usize, usize);
/// `(group_i, group_j, (w_i w_j) bits, axis_i, axis_j)`.
pub(crate) type UuKey = (usize, usize, u64, usize, usize);

/// The odd (sin) half of one second-order variation `x^{(ij)}` (theory
/// §24.10.4): what the even [`VariationObjects`] does not carry.
pub(crate) struct OddVariation {
    /// `D^{(ij)}` — the closed-form `vo` block and the antisymmetric `oo`
    /// block, square MO layout.
    pub(crate) rotation: Matrix,
    /// The ANTISYMMETRIC part of the ket multiplier `ε^{(ij)}_o`; its
    /// symmetric part is the even variation's `multiplier_mo`.
    pub(crate) multiplier_mo: Matrix,
}

/// The odd×odd trace every bilinear rotation product of the `2n+1` / `2n+2`
/// tables adds under the ket/bra substitution (theory (24.19)):
///
/// ```text
///   Tr(F · sym(X_j f Y_kᵀ + X_k f Y_jᵀ)) − Tr(f ε · sym(Y_jᵀX_k + Y_kᵀX_j))
///     = [the same with Z_j, Z_k]  − Tr(F (D_j f D_kᵀ + D_k f D_jᵀ))
///                                 + Tr(f ε (D_jᵀD_k + D_kᵀD_j)),
/// ```
///
/// for a SYMMETRIC `F` (a first-order Fock, or a variation's `K[P^δ]`) and a
/// symmetric `ε` (a first-order multiplier, or the symmetric half of a
/// second-order one). The cross terms `Z D` are antisymmetric and drop out
/// of both traces. Returns the two `D` terms.
///
/// `pub(crate)` because `response::dynamic_beta` adds exactly this per slot.
///
/// # Errors
/// A shape mismatch.
pub(crate) fn odd_odd_trace(
    propagator: &OccVirtResponsePropagator,
    fock_mo: &Matrix,
    multiplier_mo: &Matrix,
    d_j: &Matrix,
    d_k: &Matrix,
) -> Result<f64> {
    let f = &propagator.occupations;
    let mut value = -trace_ab(fock_mo, &density_uu_core(d_j, d_k, f)?, ASSEMBLY_2NP2)?;
    let mut cross = d_j.transpose().mul(d_k)?;
    cross.add_assign(&d_k.transpose().mul(d_j)?)?;
    value += trace_ab(&scale_rows(multiplier_mo, f), &cross, ASSEMBLY_2NP2)?;
    Ok(value)
}

/// What the ket/bra substitution adds to
/// [`pairing_term`](crate::response::assembly_2np2::pairing_term) evaluated
/// on the EVEN objects (theory (24.24)): for the variation `δ = x^{(ij)}` and
/// the legs `k, l`,
///
/// ```text
///   ρ^{(kl)}(x^{(ij)}) − ρ^{(kl)}_even
///     = odd_odd(K[P^δ], ε_S^δ; D_k, D_l) + odd_odd(𝐅^k, ε^k; D_l, D^δ)
///     + odd_odd(𝐅^l, ε^l; D_k, D^δ) − Tr(f ε_A^δ T_A^{(kl)}),
///   T_A^{(kl)} = Z_kᵀD_l − D_lᵀZ_k + Z_lᵀD_k − D_kᵀZ_l .
/// ```
///
/// The last term is the one product of two ANTISYMMETRIC objects in the
/// table: the odd half of the second-order multiplier against the odd half
/// of the constraint cross `Y_kᵀX_l + Y_lᵀX_k`. The unit test
/// `the_odd_pairing_correction_is_the_ket_bra_substitution` checks the whole
/// expression against the literal ket/bra form.
///
/// # Errors
/// A shape mismatch.
pub(crate) fn odd_pairing_correction(
    propagator: &OccVirtResponsePropagator,
    variation: &VariationObjects,
    odd: Option<&OddVariation>,
    leg_k: &FirstOrderLeg,
    d_k: &Matrix,
    leg_l: &FirstOrderLeg,
    d_l: &Matrix,
) -> Result<f64> {
    let f = &propagator.occupations;
    let mut value = odd_odd_trace(
        propagator,
        &variation.fock_mo,
        &variation.multiplier_mo,
        d_k,
        d_l,
    )?;
    if let Some(odd) = odd {
        let d_delta = &odd.rotation;
        value += odd_odd_trace(
            propagator,
            &leg_k.fock_mo,
            &leg_k.multiplier_mo,
            d_l,
            d_delta,
        )?;
        value += odd_odd_trace(
            propagator,
            &leg_l.fock_mo,
            &leg_l.multiplier_mo,
            d_k,
            d_delta,
        )?;
        let mut t_a = leg_k.rotation.transpose().mul(d_l)?;
        t_a.add_scaled_assign(&d_l.transpose().mul(&leg_k.rotation)?, -1.0)?;
        t_a.add_assign(&leg_l.rotation.transpose().mul(d_k)?)?;
        t_a.add_scaled_assign(&d_k.transpose().mul(&leg_l.rotation)?, -1.0)?;
        value -= trace_ab(&scale_rows(&odd.multiplier_mo, f), &t_a, ASSEMBLY_2NP2)?;
    }
    Ok(value)
}

/// `(sym, antisym)` halves of a square matrix.
pub(crate) fn symmetric_split(m: &Matrix) -> (Matrix, Matrix) {
    let n = m.nrows();
    let mut sym = Matrix::zeros(n, n);
    let mut anti = Matrix::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            sym[(r, c)] = 0.5 * (m[(r, c)] + m[(c, r)]);
            anti[(r, c)] = 0.5 * (m[(r, c)] - m[(c, r)]);
        }
    }
    (sym, anti)
}

/// `gamma(-omega_sigma; omega_1, omega_2, omega_3)` for a closed-shell
/// molecule or a collinear open shell (module docs, theory §24; the open
/// shell per spin, theory §24.11, open-shell dynamic response).
///
/// A positive damping width uses complex density derivatives with one
/// partial-pivoted factorization per distinct signed complex sum frequency.
///
/// # Undamped cost
///
/// `3 * (number of distinct |leg frequency| groups)` first-order solves plus
/// the second-order pairs of the three pairings, deduplicated by the two
/// SIGNED leg frequencies (theory §24.10.5). THG needs 6 + 9 = 15 solves,
/// the optical Kerr effect 3 + 15 = 18 (its `(-w, +w)` pairs are not
/// symmetric in their axes), dc-Kerr 6 + 18 = 24, and the static arguments
/// 3 + 6 = 9 — the same nine the static route spends, which is what makes the
/// static limit an identity rather than a coincidence. The odd halves of the
/// legs and pairs are closed form and cost no solve. An open shell spends
/// the same counts, each solve one coupled two-spin CG.
///
/// # Errors
///
/// The molecular applicability predicate, invalid frequencies or widths, and
/// undamped requests at or beyond the near-resonant boundary are checked.
pub fn dynamic_second_hyperpolarizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    frequencies: &GammaFrequencies,
    options: &DynamicGammaOptions,
) -> Result<DynamicHyperpolarizability> {
    // Only the two things that need the MOLECULE live here: everything else
    // is a property of the arguments or of the converged state, and belongs
    // to `dynamic_gamma_from_state` so that a caller who already has a state
    // (the CLI, Python) gets the same guards instead of a subset.
    frequencies.validate()?;
    // Ahead of the SCF: an inadmissible request must cost nothing.
    options.validate()?;
    analytic_second_hyperpolarizability_scope(molecule, scf_options)?;
    let scf_options = &crate::nn::path::fitted(scf_options, molecule)?;
    let mut generated = calculator.generate_scf_state(molecule, scf_options.clone())?;
    dynamic_gamma_from_state(&mut generated, scf_options, frequencies, options)
}

/// [`dynamic_second_hyperpolarizability`] on an already-converged state.
///
/// Carries every guard of [`dynamic_second_hyperpolarizability`]: the
/// arguments, the solver controls, the damping width and the periodic
/// refusal. An UNRESTRICTED state is routed to the per-spin engine
/// (`response::dynamic_open_shell`, theory §24.11, open-shell dynamic response); until
/// that stage it was refused here at open-shell second-order response.
///
/// The periodic one was MISSING, and this paragraph said the
/// contract was "not weaker" anyway, excusing the gap with "which needs the
/// molecule". The molecule is right there on the state
/// (`generated.scc_potential.molecule`) — `response::second_order` guards the
/// same way from the same field — so a caller entering here with a periodic
/// state got a γ built from the molecular position-operator right-hand side,
/// labelled [`Provenance::Analytic`]. Both in-tree callers (the SCF-owning
/// wrapper and `cli.rs::report_gamma`) ask
/// [`crate::response::second_hyperpolarizability::analytic_second_hyperpolarizability_applies`]
/// first, so no shipped path was wrong; the hole was on the Rust API, which
/// is one of design §11c's three surfaces (a review). Since
/// Open-shell dynamic response both ask the spin-agnostic
/// [`analytic_second_hyperpolarizability_scope`] (the wrapper here; the CLI
/// in its surface commit).
///
/// # Errors
/// As [`dynamic_second_hyperpolarizability`], minus only the SCF itself. The
/// model reachability gate is asked here too, from the state's own molecule
/// — this line said "minus the model reachability gate",
/// which was the gap described above rather than a design.
pub fn dynamic_gamma_from_state(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    frequencies: &GammaFrequencies,
    options: &DynamicGammaOptions,
) -> Result<DynamicHyperpolarizability> {
    frequencies.validate()?;
    // Repeated rather than assumed: this is a public entry point, and the
    // checks are pure, so a caller who comes in here holds the same contract
    // as one who comes in through the SCF-owning wrapper.
    options.validate()?;
    // The periodic half of that contract, from the state's own molecule
    // (a review — see this function's doc comment). The
    // message is the shared one, so the two entry points cannot drift. The
    // SPIN-agnostic scope: an unrestricted state takes the per-spin engine
    // below (open-shell dynamic response, theory §24.11) instead of the open-shell second-order response refusal
    // it met until then.
    super::hyperpolarizability::require_fixed_basis_for_nonlinear_response(
        super::polarizability::has_iterated_basis(generated, options_scf),
        "second hyperpolarizability",
        "third",
    )?;
    let post = crate::solvation::cpcmx_post::requested(options_scf);
    if options.time_odd_exchange {
        crate::response::time_odd_exchange::refuse_unsupported(
            generated,
            "the frequency-dependent second hyperpolarizability",
            false,
            post,
            options.damping,
        )?;
    }
    if post
        && crate::solvation::cpcmx_post::electric::is_driven(
            frequencies.is_static(),
            options.damping,
        )
    {
        use crate::solvation::cpcmx_post::electric;
        let conductor = electric::conductor_options(options_scf);
        let mut result = dynamic_gamma_from_state(generated, &conductor, frequencies, options)?;
        let correction = electric::driven_corrections(
            generated,
            options_scf,
            &[&frequencies.input],
            options.damping,
            &options.solver,
        )?
        .remove(0);
        correction
            .status
            .check("post-SCF CPCM-X quasi-energy response", &options.assembly)?;
        for (index, value) in correction.values.iter().enumerate() {
            result.tensor[index / 27][index / 9 % 3][index / 3 % 3][index % 3] += value.re;
            if let Some(imaginary) = result.tensor_imaginary.as_mut() {
                imaginary[index / 27][index / 9 % 3][index / 3 % 3][index % 3] += value.im;
            }
        }
        let values: Vec<faer::c64> = (0..correction.values.len())
            .map(|index| {
                faer::c64::new(
                    result.tensor[index / 27][index / 9 % 3][index / 3 % 3][index % 3],
                    result
                        .tensor_imaginary
                        .map_or(0.0, |imaginary| imaginary[index / 27][index / 9 % 3][index / 3 % 3][index % 3]),
                )
            })
            .collect();
        let symmetry = damped::symmetry(&values, &frequencies.leg_frequencies());
        result.kleinman_dispersion = symmetry.dispersion;
        result.intrinsic_asymmetry = symmetry.intrinsic;
        result.overall_permutation_residual = symmetry.overall;
        result.converged &= correction.status.converged;
        result.max_cg_residual = result.max_cg_residual.max(correction.status.max_residual);
        result.solve_count += correction.count;
        result.warnings.push(electric::DRIVEN_NOTE.into());
        return Ok(result);
    }
    let equilibrium = frequencies.is_static()
        && options.damping.is_none()
        && generated
            .electronic_state
            .electronic_kt
            .is_some_and(|kt| kt > 0.0);
    if post || equilibrium {
        use crate::response::second_hyperpolarizability::{GammaOptions, static_gamma_from_state};
        analytic_second_hyperpolarizability_scope(&generated.scc_potential.molecule, options_scf)?;
        let static_options = GammaOptions {
            solver: options.solver,
            assembly: options.assembly,
        };
        let gamma = static_gamma_from_state(generated, options_scf, &static_options)?;
        let (intrinsic_asymmetry, overall_permutation_residual) =
            permutation_residuals(&gamma.tensor, frequencies);
        return Ok(DynamicHyperpolarizability {
            tensor: gamma.tensor,
            tensor_imaginary: None,
            damping: None,
            frequencies: *frequencies,
            omega_sigma: frequencies.omega_sigma(),
            lowest_excitation: None,
            resonance_margin: None,
            converged: gamma.converged,
            max_cg_residual: gamma.max_cg_residual,
            solve_count: gamma.solve_count,
            kleinman_dispersion: gamma.permutation_asymmetry(),
            intrinsic_asymmetry,
            overall_permutation_residual,
            warnings: gamma.warnings,
            provenance: gamma.provenance,
        });
    }
    analytic_second_hyperpolarizability_scope(&generated.scc_potential.molecule, options_scf)?;
    let thermal = damped::is_thermal(generated);
    // The same allow-list on the CONVERGED state's class:
    // the scope above was asked of the options, this is what the SCF
    // produced. The restricted class takes the closed-shell assembly, the
    // collinear unrestricted class (a `force_unrestricted` singlet included —
    // the closed-shell-limit gate) the per-spin engine, and a class added
    // later is refused by its label before any solve.
    let class = generated.reference_class();
    let open_shell = if class.is_restricted() {
        false
    } else if class.is_unrestricted() {
        true
    } else {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the frequency-dependent second hyperpolarizability of the {} reference (the \
                 per-spin engine serves the restricted and the collinear unrestricted classes)",
                class.label()
            ),
            stage: "open-shell dynamic response (theory §24.11)".to_string(),
        });
    };
    let plan = FrequencyPlan::new(frequencies);
    let mut warnings: Vec<String> = Vec::new();

    // ---- the resonance test, BEFORE any solve -----------------------------
    let (lowest_excitation, resonance_margin) = if frequencies.is_static() {
        (None, None)
    } else {
        // ONE cheap lowest-root Davidson, before any response solve: an
        // inadmissible set of arguments must cost a root and nothing else.
        let dynamic = DynamicPolarizabilityOptions {
            near_resonance_window: options.near_resonance_window,
            ..DynamicPolarizabilityOptions::default()
        };
        let omega_1 = if thermal {
            crate::response::dynamic_polarizability::ensemble::lowest_excitation(
                generated,
                options_scf,
                &dynamic,
            )?
        } else if options.time_odd_exchange {
            crate::response::time_odd_exchange::lowest_excitation_of_state(
                generated,
                options_scf,
                &dynamic,
            )?
        } else {
            let spectrum = rpa_field_spectrum(generated, options_scf, 1, &dynamic)?;
            *spectrum.omegas.first().ok_or_else(|| {
                GxtbError::InvalidInput("dynamic gamma: the RPA spectrum returned no root".into())
            })?
        };
        let margin = frequencies.resonance_margin(
            omega_1,
            options.near_resonance_window,
            options.damping.is_none(),
        )?;
        (Some(omega_1), Some(margin))
    };

    if let Some(width) = options.damping.or_else(|| thermal.then_some(0.0)) {
        let response = damped::tensor(
            generated,
            options_scf,
            &frequencies.input,
            width,
            &options.solver,
        )?;
        response
            .status
            .check("collisionless nonlinear response", &options.assembly)?;
        let mut tensor = [[[[0.0; 3]; 3]; 3]; 3];
        let mut imaginary = [[[[0.0; 3]; 3]; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let value = response.values[3 * (3 * (3 * (a) + b) + c) + d];
                        tensor[a][b][c][d] = value.re;
                        imaginary[a][b][c][d] = value.im;
                    }
                }
            }
        }
        let sym = damped::symmetry(&response.values, &frequencies.leg_frequencies());
        if options.damping.is_some() {
            warnings.push(format!("Causal density response with adiabatic width {width} Eh per incident field. A sum over m incident fields has width m times the input width. The output-leg permutation residual measures dispersion and absorption."));
            if thermal {
                warnings.push("Collisionless nonlinear response on the converged fractional occupations. The signed frequency sums include the widths of their incident fields.".into());
            }
        } else {
            warnings.push("Lossless collisionless nonlinear response on the converged fractional occupations. The density eigenvalues stay fixed, including at zero signed frequency sums.".into());
        }
        if !response.status.converged {
            warnings.push(format!("The complex response missed the requested tolerance, with a maximum relative residual of {:.3e}.",response.status.max_residual));
        }
        return Ok(DynamicHyperpolarizability {
            tensor,
            tensor_imaginary: options.damping.map(|_| imaginary),
            damping: options.damping,
            frequencies: *frequencies,
            omega_sigma: frequencies.omega_sigma(),
            lowest_excitation,
            resonance_margin,
            converged: response.status.converged,
            max_cg_residual: response.status.max_residual,
            solve_count: response.count,
            kleinman_dispersion: sym.dispersion,
            intrinsic_asymmetry: sym.intrinsic,
            overall_permutation_residual: sym.overall,
            warnings,
            provenance: response.status.provenance(),
        });
    }
    // ---- the tensor: the closed-shell assembly, or the per-spin one -------
    let (tensor, solve_count, converged, max_residual) = if open_shell {
        let outcome = crate::response::dynamic_open_shell::gamma_tensor_open_shell(
            generated,
            options_scf,
            options,
            &plan,
        )?;
        warnings.extend(outcome.warnings);
        (
            outcome.tensor,
            outcome.solve_count,
            outcome.converged,
            outcome.max_residual,
        )
    } else {
        restricted_gamma_tensor(generated, options_scf, options, &plan, &mut warnings)?
    };

    let kleinman_dispersion = full_permutation_residual(&tensor);
    let (intrinsic_asymmetry, overall_permutation_residual) =
        permutation_residuals(&tensor, frequencies);
    warnings.push(format!(
        "MODEL [gamma(w)] {} with omega_sigma = {:.6} Eh, the sum of the inputs by \
         construction; what is ASSERTED is the three PAIRING-frequency equalities that \
         follow from it, without which a pairing would not be one frequency-consistent \
         object. The objects solved are {} (theory 24.3); every leg enters the assembly \
         through its SIGNED response U(+-w) = Z +- w Delta^-1 Z and every pair with its odd \
         sector (theory 24.10). Kleinman symmetry is NOT expected at finite frequency and its \
         residual {:.3e} is reported as DISPERSION. The INPUT-leg permutation residual {:.3e} \
         IS a gate (the assembly imposes it); the OUTPUT-leg (lossless overall permutation) \
         residual {:.3e} is MEASURED - the 2n+2 assembly does not impose it, so it checks the \
         solves and the signed legs rather than the arithmetic (theory 24.10.6)",
        frequencies.label(),
        frequencies.omega_sigma(),
        frequencies.object_frequency_line(),
        kleinman_dispersion,
        intrinsic_asymmetry,
        overall_permutation_residual
    ));
    if open_shell {
        warnings.push(
            "MODEL [gamma(w), open shell] collinear unrestricted reference (theory 24.11): \
             every leg and every pair is ONE coupled two-spin solve (the UCPHF kernel couples \
             the channels through the even halves only), each channel's odd half is closed \
             form, D^s = w (Delta^s)^-1 Z^s, and the odd corrections are summed over the two \
             channels"
                .to_string(),
        );
    }

    Ok(DynamicHyperpolarizability {
        tensor,
        tensor_imaginary: None,
        damping: None,
        frequencies: *frequencies,
        omega_sigma: frequencies.omega_sigma(),
        lowest_excitation,
        resonance_margin,
        converged,
        max_cg_residual: max_residual,
        solve_count,
        kleinman_dispersion,
        intrinsic_asymmetry,
        overall_permutation_residual,
        warnings,
        provenance: if converged {
            Provenance::Analytic
        } else {
            Provenance::Unconverged {
                residual: max_residual,
                iterations: 0,
            }
        },
    })
}

/// The CLOSED-SHELL tensor of [`dynamic_gamma_from_state`] — its body until
/// open-shell dynamic response, moved here verbatim so the open-shell engine
/// (`response::dynamic_open_shell`) sits beside it rather than inside it.
/// Returns `(tensor, solve_count, converged, max_residual)`; the solver
/// warnings are appended to `warnings`.
fn restricted_gamma_tensor(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    options: &DynamicGammaOptions,
    plan: &FrequencyPlan,
    warnings: &mut Vec<String>,
) -> Result<([[[[f64; 3]; 3]; 3]; 3], usize, bool, f64)> {
    // ---- the legs, one set per |w| group -----------------------------------
    let density_total = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("converged density"))?
        .clone();
    let field_operators = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let (propagator, system) = restricted_system(generated)?;
    let overlap = generated
        .electronic_state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("overlap"))?;
    let sc = overlap.mul(&propagator.orbital_coefficients)?;
    let sc_t = sc.transpose();
    let scale = frequency_shift_scale(&propagator)?;
    let odd = if options.time_odd_exchange {
        Some(
            crate::response::time_odd_exchange::TimeOddExchange::restricted(
                generated,
                &propagator,
            )?,
        )
    } else {
        None
    };

    let mut solve_count = 0usize;
    let mut converged = true;
    let mut max_residual = 0.0_f64;
    let mut legs: Vec<Vec<FirstOrderLeg>> = Vec::with_capacity(plan.groups.len());
    for omega in &plan.groups {
        let mut group_legs = Vec::with_capacity(3);
        for axis in 0..3 {
            let (leg, report) = field_leg_at_frequency_with(
                generated,
                options_scf,
                &propagator,
                &system,
                &sc,
                &sc_t,
                &scale,
                &field_operators,
                axis,
                *omega,
                &options.solver,
                odd.as_ref(),
            )?;
            solve_count += 1;
            converged &= report.0;
            max_residual = max_residual.max(report.1);
            warnings.extend(report.2);
            group_legs.push(leg);
        }
        legs.push(group_legs);
    }

    // ---- the signed legs, one per SLOT -------------------------------------
    // The solve is even in w and is shared by a |w| group; the odd half
    // D = w Delta^-1 Z is not, so every slot carries its own sign. A static
    // slot's D is an exact zero (theory 24.10.1).
    let signed: Vec<Vec<SignedFirstOrder>> = (0..4)
        .map(|slot| {
            (0..3)
                .map(|axis| {
                    let rotation = &legs[plan.slot_group[slot]][axis].rotation;
                    let omega = plan.slot_frequency[slot];
                    match &odd {
                        None => SignedFirstOrder::time_even(&propagator, rotation, omega),
                        Some(odd) => Ok(SignedFirstOrder {
                            parity: crate::response::perturbation::OperatorParity::Hermitian,
                            omega,
                            even: rotation.clone(),
                            odd: odd
                                .odd_half(omega, std::slice::from_ref(rotation))?
                                .remove(0),
                        }),
                    }
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    // The odd objects of every slot leg and the leg charge responses
    // (time-odd exchange only).
    let odd_legs: Vec<Vec<crate::response::time_odd_exchange::OddLeg>> = match &odd {
        None => Vec::new(),
        Some(odd) => (0..4)
            .map(|slot| {
                (0..3)
                    .map(|axis| odd.leg(0, &signed[slot][axis].even, &signed[slot][axis].odd))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?,
    };
    let leg_charges: Vec<Vec<Vec<f64>>> = match &odd {
        None => Vec::new(),
        Some(odd) => (0..4)
            .map(|slot| {
                (0..3)
                    .map(|axis| {
                        odd.shell_charge_response(
                            &generated.scc_potential,
                            &legs[plan.slot_group[slot]][axis].density,
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?,
    };
    // Per stored pair: the odd leg of the variation (filled after the
    // variations are built).
    let mut pair_slots: Vec<(usize, usize, usize, usize)> = Vec::new();

    // ---- the second-order pairs of the three pairings ----------------------
    // `fourth_derivative` reads `variations[p]` for the FIRST pair of
    // `PAIRINGS[p]`, i.e. the slot pairs (0,1), (0,2), (0,3). Those are the
    // only pair SOLVES the assembly needs; the six `UuBlock`s come from the
    // legs directly.
    //
    // Two pairings whose legs carry the same SIGNED frequencies are the SAME
    // object and are solved once (theory 24.10.5). Deduplicating on the
    // magnitude of the pair frequency alone, as this loop did before
    // Signed dynamic-response legs, identified a (-w, +w) pair with its axis-swapped (+w, -w)
    // partner, whose odd half has the opposite sign. At static arguments
    // every key coincides with the old one, which is what makes them spend
    // exactly the nine solves the static route spends — the identity gate
    // asserts the count as well as the numbers.
    let mut pair_store: Vec<SecondOrderPairObjects> = Vec::new();
    let mut odd_store: Vec<Option<OddVariation>> = Vec::new();
    let mut pair_index: HashMap<PairKey, usize> = HashMap::new();
    for pairing in &PAIRINGS {
        let (slot_i, slot_j) = pairing[0];
        let (gi, gj) = (plan.slot_group[slot_i], plan.slot_group[slot_j]);
        for axis_i in 0..3 {
            for axis_j in 0..3 {
                let key = plan.pair_key(slot_i, slot_j, axis_i, axis_j);
                if pair_index.contains_key(&key) {
                    continue;
                }
                let (ai, aj) = (key.4, key.5);
                let leg_a = &legs[gi][ai];
                let leg_b = &legs[gj][aj];
                let (signed_a, signed_b) = (&signed[slot_i][ai], &signed[slot_j][aj]);
                let frozen_pair =
                    frozen_pair_objects(None, leg_a.id, leg_b.id, &leg_a.density, &leg_b.density)?;
                let odd_pair = match &odd {
                    None => None,
                    Some(odd) => {
                        let (oa, ob) = (&odd_legs[slot_i][ai], &odd_legs[slot_j][aj]);
                        let potential = &generated.scc_potential;
                        let base = &generated.shell_charges;
                        let mut derivative = odd.kernel_charge_derivative(
                            potential,
                            base,
                            &leg_charges[slot_i][ai],
                            &ob.density,
                        )?;
                        derivative.add_assign(&odd.kernel_charge_derivative(
                            potential,
                            base,
                            &leg_charges[slot_j][aj],
                            &oa.density,
                        )?)?;
                        Some(crate::response::time_odd_exchange::OddPair {
                            odd,
                            channel: 0,
                            leg_a: oa,
                            leg_b: ob,
                            symmetric_fock_ao: odd.symmetric_cross_fock(
                                0,
                                potential,
                                base,
                                &oa.density,
                                &ob.density,
                            )?,
                            kernel_derivative_ao: derivative,
                        })
                    }
                };
                let response = second_order_pair_response_time_odd(
                    generated,
                    options_scf,
                    &options.solver,
                    &propagator,
                    &system,
                    leg_a,
                    leg_b,
                    &frozen_pair,
                    Some(SignedPair {
                        leg_a: signed_a,
                        leg_b: signed_b,
                        sc: &sc,
                        sc_t: &sc_t,
                        scale: &scale,
                    }),
                    odd_pair.as_ref(),
                )?;
                solve_count += 1;
                converged &= response.even.report.converged;
                max_residual = max_residual.max(response.even.report.max_residual);
                warnings.extend(response.even.report.warnings.iter().cloned());
                let mut objects = second_order_pair_objects(
                    generated,
                    options_scf,
                    &propagator,
                    &system,
                    leg_a,
                    leg_b,
                    &frozen_pair,
                    &response.even,
                )?;
                // A pair with a dynamic leg: the multiplier of the static
                // Hermitian form is replaced by the KET multiplier (24.23),
                // whose symmetric half is the even variation's and whose
                // antisymmetric half travels with the odd rotation.
                let odd_variation = if signed_a.is_static() && signed_b.is_static() {
                    None
                } else {
                    let mut fock_mo = propagator.fock_to_mo(&objects.fock_ao)?;
                    // With the time-odd exchange the multiplier takes the FULL
                    // Focks: the symmetric cross potential of the odd energy,
                    // and the antisymmetric first- and second-order Focks.
                    let (full_a, full_b);
                    let (leg_a_full, leg_b_full) = match &odd_pair {
                        None => (leg_a, leg_b),
                        Some(pair) => {
                            fock_mo.add_assign(&propagator.fock_to_mo(&pair.symmetric_fock_ao)?)?;
                            fock_mo
                                .add_assign(&pair.second_order_fock_mo(&response.odd_rotation)?)?;
                            let mut a = leg_a.clone();
                            a.fock_mo.add_assign(&pair.leg_a.fock_mo)?;
                            let mut b = leg_b.clone();
                            b.fock_mo.add_assign(&pair.leg_b.fock_mo)?;
                            full_a = a;
                            full_b = b;
                            (&full_a, &full_b)
                        }
                    };
                    let ket_multiplier = signed_second_order_multiplier(
                        &propagator,
                        leg_a_full,
                        signed_a,
                        leg_b_full,
                        signed_b,
                        &objects.rotation,
                        &response.odd_rotation,
                        &fock_mo,
                    )?;
                    let (even_part, odd_part) = symmetric_split(&ket_multiplier);
                    objects.multiplier_mo = even_part;
                    Some(OddVariation {
                        rotation: response.odd_rotation.clone(),
                        multiplier_mo: odd_part,
                    })
                };
                pair_index.insert(key, pair_store.len());
                pair_store.push(objects);
                odd_store.push(odd_variation);
                pair_slots.push((slot_i, slot_j, ai, aj));
            }
        }
    }

    // ---- the hoisted kernel tables ----------------------------------------
    let frozen = FourthOrderFrozen::field_quadruple()?;
    let (uu_blocks, variation_store) = {
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let mut kernel = |dp: &Matrix| -> Result<Matrix> {
            cpscf_analytic_kernel_apply(state, potential, options_scf, dp)
        };
        // One block per (group, group, w_i w_j, canonical axes). The kernel
        // sees only the SYMMETRIC part of P^{(ij)}_UU, which is the Z-leg
        // block minus D_i f D_jᵀ + D_j f D_iᵀ (theory (24.18)); with a static
        // slot in the pair the product is zero and the block is built
        // exactly as the static route builds it.
        let mut uu_blocks: HashMap<UuKey, UuBlock> = HashMap::new();
        for ((i, j), _) in SLOT_PAIRS.iter() {
            let (gi, gj) = (plan.slot_group[*i], plan.slot_group[*j]);
            for axis_i in 0..3 {
                for axis_j in 0..3 {
                    let key = plan.uu_key(*i, *j, axis_i, axis_j);
                    if uu_blocks.contains_key(&key) {
                        continue;
                    }
                    let (ai, aj) = (key.3, key.4);
                    let block = if signed[*i][ai].is_static() || signed[*j][aj].is_static() {
                        UuBlock::new(&propagator, &legs[gi][ai], &legs[gj][aj], &mut kernel)?
                    } else {
                        let f = &propagator.occupations;
                        let mut core =
                            density_uu_core(&legs[gi][ai].rotation, &legs[gj][aj].rotation, f)?;
                        core.add_scaled_assign(
                            &density_uu_core(&signed[*i][ai].odd, &signed[*j][aj].odd, f)?,
                            -1.0,
                        )?;
                        let density = to_ao(&propagator, &core)?;
                        let applied = kernel(&density)?;
                        UuBlock {
                            density,
                            kernel: applied,
                        }
                    };
                    uu_blocks.insert(key, block);
                }
            }
        }
        let mut variation_store: Vec<VariationObjects> = Vec::with_capacity(pair_store.len());
        for pair in &pair_store {
            variation_store.push(VariationObjects::new(&propagator, pair, &mut kernel)?);
        }
        (uu_blocks, variation_store)
    };

    // ---- the time-odd objects of the variations and UU blocks -------------
    let odd_variations: Vec<(crate::response::time_odd_exchange::OddLeg, Vec<f64>)> = match &odd {
        None => Vec::new(),
        Some(odd) => variation_store
            .iter()
            .zip(&odd_store)
            .map(|(variation, odd_half)| {
                let norb = propagator.num_orbitals();
                let zero = Matrix::zeros(norb, norb);
                let d = odd_half.as_ref().map_or(&zero, |o| &o.rotation);
                Ok((
                    odd.leg(0, &variation.rotation, d)?,
                    odd.shell_charge_response(&generated.scc_potential, &variation.density)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?,
    };
    let _ = &pair_slots;
    let mut odd_uu_cache: HashMap<
        (usize, usize, usize, usize),
        crate::response::time_odd_exchange::OddUuBlock,
    > = HashMap::new();
    let mut uu_charge_cache: HashMap<UuKey, Vec<f64>> = HashMap::new();
    if let Some(odd) = &odd {
        for ((i, j), _) in SLOT_PAIRS.iter() {
            for axis_i in 0..3 {
                for axis_j in 0..3 {
                    odd_uu_cache.insert(
                        (*i, *j, axis_i, axis_j),
                        odd.uu_block(0, &odd_legs[*i][axis_i], &odd_legs[*j][axis_j])?,
                    );
                    let key = plan.uu_key(*i, *j, axis_i, axis_j);
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        uu_charge_cache.entry(key)
                    {
                        entry.insert(odd.shell_charge_response(
                            &generated.scc_potential,
                            &uu_blocks[&key].density,
                        )?);
                    }
                }
            }
        }
    }

    // ---- the component loop ------------------------------------------------
    let state = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let mut g_cache: HashMap<(usize, usize), Matrix> = HashMap::new();
    let mut h_cache: HashMap<(usize, usize, usize), Matrix> = HashMap::new();
    let mut tensor = [[[[0.0; 3]; 3]; 3]; 3];
    let status = SolveStatus {
        converged,
        max_residual,
        iterations: 0,
    };
    for alpha in 0..3 {
        for beta in 0..3 {
            for gamma in 0..3 {
                for delta in 0..3 {
                    let axes = [alpha, beta, gamma, delta];
                    let component_legs: [&FirstOrderLeg; 4] =
                        std::array::from_fn(|slot| &legs[plan.slot_group[slot]][axes[slot]]);
                    let leg_id: [usize; 4] =
                        std::array::from_fn(|slot| plan.slot_group[slot] * 3 + axes[slot]);
                    let uu: [&UuBlock; 6] = std::array::from_fn(|slot| {
                        let ((i, j), _) = SLOT_PAIRS[slot];
                        &uu_blocks[&plan.uu_key(i, j, axes[i], axes[j])]
                    });
                    let pair_of: [usize; 3] = std::array::from_fn(|p| {
                        let (i, j) = PAIRINGS[p][0];
                        pair_index[&plan.pair_key(i, j, axes[i], axes[j])]
                    });
                    let variation: [&VariationObjects; 3] =
                        std::array::from_fn(|p| &variation_store[pair_of[p]]);
                    // The cache keys follow the STATIC route's own tables so
                    // that the static arguments reproduce it bit for bit:
                    // `g` is indexed by the ORDERED pair there (its table is
                    // not sorted), while `h` is indexed by the SORTED triple
                    // with every permutation mapped onto it. For `h` that
                    // means the value must also be COMPUTED in sorted leg
                    // order — `restricted_h_trilinear` is symmetric in exact
                    // arithmetic but not in the last bits, and computing it
                    // in whatever order the assembly happened to ask first
                    // moved 40 of 81 components off the static value in their
                    // final ulps.
                    let mut g = |a: &Matrix, b: &Matrix| -> Result<Matrix> {
                        let key = leg_pair_key(&leg_id, &component_legs, a, b);
                        match key.and_then(|k| g_cache.get(&k).cloned()) {
                            Some(cached) => Ok(cached),
                            None => {
                                let value =
                                    restricted_g_bilinear(state, potential, options_scf, a, b)?;
                                if let Some(k) = key {
                                    g_cache.insert(k, value.clone());
                                }
                                Ok(value)
                            }
                        }
                    };
                    let mut h = |a: &Matrix, b: &Matrix, c: &Matrix| -> Result<Matrix> {
                        let key = leg_key_triple(&leg_id, &component_legs, a, b, c);
                        match key.and_then(|k| h_cache.get(&k).cloned()) {
                            Some(cached) => Ok(cached),
                            None => {
                                let (x, y, z) = match key {
                                    Some((i, j, k)) => (
                                        density_of(&leg_id, &component_legs, i).unwrap_or(a),
                                        density_of(&leg_id, &component_legs, j).unwrap_or(b),
                                        density_of(&leg_id, &component_legs, k).unwrap_or(c),
                                    ),
                                    None => (a, b, c),
                                };
                                let value =
                                    restricted_h_trilinear(state, potential, options_scf, x, y, z)?;
                                if let Some(k) = key {
                                    h_cache.insert(k, value.clone());
                                }
                                Ok(value)
                            }
                        }
                    };
                    // `gamma = -E^(4)`, the SAME sign convention the static
                    // route carries (`alpha = -E''`, `beta = -E'''`). The
                    // identity gate is what caught this missing minus: the
                    // static comparison failed by exactly twice the component.
                    let mut e4 = fourth_derivative(
                        &propagator,
                        component_legs,
                        uu,
                        variation,
                        &frozen,
                        &mut g,
                        &mut h,
                        status,
                        &options.assembly,
                    )?;
                    // The ket/bra substitution beyond the even objects
                    // (theory (24.24)): per pairing, the odd×odd products the
                    // even pairing term cannot see. The h, g and K[P_UU]
                    // terms already carry theirs through the symmetric UU
                    // blocks. SKIPPED, not added as a zero, when every odd
                    // half involved is an exact zero — the static arguments.
                    for (p, pairing) in PAIRINGS.iter().enumerate() {
                        let (k, l) = pairing[1];
                        let odd = odd_store[pair_of[p]].as_ref();
                        let (signed_k, signed_l) = (&signed[k][axes[k]], &signed[l][axes[l]]);
                        if odd.is_none() && (signed_k.is_static() || signed_l.is_static()) {
                            continue;
                        }
                        e4 += odd_pairing_correction(
                            &propagator,
                            variation[p],
                            odd,
                            component_legs[k],
                            &signed_k.odd,
                            component_legs[l],
                            &signed_l.odd,
                        )?;
                    }
                    if let Some(odd) = &odd {
                        let legs_odd: [&crate::response::time_odd_exchange::OddLeg; 4] =
                            std::array::from_fn(|slot| &odd_legs[slot][axes[slot]]);
                        let charges: [&[f64]; 4] =
                            std::array::from_fn(|slot| leg_charges[slot][axes[slot]].as_slice());
                        let uu_odd: [&crate::response::time_odd_exchange::OddUuBlock; 6] =
                            std::array::from_fn(|p| {
                                let ((i, j), _) = SLOT_PAIRS[p];
                                &odd_uu_cache[&(i, j, axes[i], axes[j])]
                            });
                        let uu_q: [&[f64]; 6] = std::array::from_fn(|p| {
                            let ((i, j), _) = SLOT_PAIRS[p];
                            uu_charge_cache[&plan.uu_key(i, j, axes[i], axes[j])].as_slice()
                        });
                        let variations: [(&crate::response::time_odd_exchange::OddLeg, &[f64]); 3] =
                            std::array::from_fn(|p| {
                                let (leg, q) = &odd_variations[pair_of[p]];
                                (leg, q.as_slice())
                            });
                        e4 += crate::response::time_odd_exchange::gamma_correction(
                            odd,
                            0,
                            potential,
                            &generated.shell_charges,
                            legs_odd,
                            charges,
                            uu_odd,
                            uu_q,
                            variations,
                        )?;
                    }
                    tensor[alpha][beta][gamma][delta] = -e4;
                }
            }
        }
    }
    Ok((tensor, solve_count, converged, max_residual))
}

/// Identify a density by pointer against this component's four legs, so the
/// kernel tables can be memoized. A miss simply computes (correctness never
/// depends on the identification).
fn leg_index_of(
    leg_id: &[usize; 4],
    legs: &[&FirstOrderLeg; 4],
    density: &Matrix,
) -> Option<usize> {
    let target = density.data().as_ptr();
    legs.iter()
        .position(|leg| leg.density.data().as_ptr() == target)
        .map(|slot| leg_id[slot])
}

/// The ORDERED pair key of `g` — the static route's `g` table is not sorted,
/// so neither is this.
fn leg_pair_key(
    leg_id: &[usize; 4],
    legs: &[&FirstOrderLeg; 4],
    a: &Matrix,
    b: &Matrix,
) -> Option<(usize, usize)> {
    Some((
        leg_index_of(leg_id, legs, a)?,
        leg_index_of(leg_id, legs, b)?,
    ))
}

/// The density of the leg with this flat id, for recomputing a cached kernel
/// in the CANONICAL argument order rather than the order it was first asked
/// in.
fn density_of<'a>(
    leg_id: &[usize; 4],
    legs: &'a [&'a FirstOrderLeg; 4],
    id: usize,
) -> Option<&'a Matrix> {
    leg_id
        .iter()
        .position(|candidate| *candidate == id)
        .map(|slot| &legs[slot].density)
}

fn leg_key_triple(
    leg_id: &[usize; 4],
    legs: &[&FirstOrderLeg; 4],
    a: &Matrix,
    b: &Matrix,
    c: &Matrix,
) -> Option<(usize, usize, usize)> {
    let mut key = [
        leg_index_of(leg_id, legs, a)?,
        leg_index_of(leg_id, legs, b)?,
        leg_index_of(leg_id, legs, c)?,
    ];
    key.sort_unstable();
    Some((key[0], key[1], key[2]))
}

/// The worst residual of the FULL 24-permutation symmetry, relative to the
/// largest component (theory §24.6: at finite frequency this is DISPERSION).
fn full_permutation_residual(tensor: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
    let mut scale = 0.0_f64;
    for cube in tensor {
        for plane in cube {
            for row in plane {
                for value in row {
                    scale = scale.max(value.abs());
                }
            }
        }
    }
    if scale <= 0.0 {
        return 0.0;
    }
    let mut worst = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    let reference = tensor[a][b][c][d];
                    for permuted in index_permutations([a, b, c, d]) {
                        worst = worst.max(
                            (reference
                                - tensor[permuted[0]][permuted[1]][permuted[2]][permuted[3]])
                                .abs(),
                        );
                    }
                }
            }
        }
    }
    worst / scale
}

/// The two permutation residuals that ARE identities at these arguments,
/// measured APART because the assembly treats them differently (theory
/// §24.6).
///
/// Returned as `(intrinsic, overall)`:
///
/// * **intrinsic** — exchanges two INPUT legs (slots 1..3) carrying the same
///   frequency. Those legs come from the same `|w|` group, and every pair
///   they enter maps onto a pair at the same frequency, so the assembly
///   substitutes literally the same cached objects: this is STRUCTURAL and
///   is a GATE.
/// * **overall** — exchanges an input leg with the OUTPUT leg (slot 0) when
///   they carry the same frequency. For a lossless (undamped) response that
///   is just as true an identity, but the `2n+2` assembly does NOT impose
///   it: `fourth_derivative` reads `variations[p]` for the slot pairs
///   `(0,1)`, `(0,2)`, `(0,3)`, so slot 0 enters every pairing and the other
///   three do not. This is therefore a MEASUREMENT of the assembly, the same
///   kind of number `beta`'s `permutation_asymmetry` is, and it is reported
///   rather than gated.
///
/// The distinction is not cosmetic. At static arguments and for THG the two
/// numbers are both machine precision; for the optical Kerr effect, where
/// slot 0 and slot 3 BOTH carry `-w`, the overall residual is resolvable
/// (1.06e-6 on water at `w = 0.03`) while the intrinsic one stays at ~1e-16.
/// Reporting one number for both would have printed that 1.06e-6 under the
/// word "gate".
fn permutation_residuals(
    tensor: &[[[[f64; 3]; 3]; 3]; 3],
    frequencies: &GammaFrequencies,
) -> (f64, f64) {
    let legs = frequencies.leg_frequencies();
    let mut scale = 0.0_f64;
    for cube in tensor {
        for plane in cube {
            for row in plane {
                for value in row {
                    scale = scale.max(value.abs());
                }
            }
        }
    }
    if scale <= 0.0 {
        return (0.0, 0.0);
    }
    let mut intrinsic = 0.0_f64;
    let mut overall = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    let axes = [a, b, c, d];
                    let reference = tensor[a][b][c][d];
                    for slot_i in 0..4 {
                        for slot_j in (slot_i + 1)..4 {
                            if legs[slot_i] != legs[slot_j] {
                                continue;
                            }
                            let mut swapped = axes;
                            swapped.swap(slot_i, slot_j);
                            let residual = (reference
                                - tensor[swapped[0]][swapped[1]][swapped[2]][swapped[3]])
                                .abs();
                            // Slot 0 is the OUTPUT leg. A swap that touches
                            // it is the lossless overall permutation
                            // symmetry, which the assembly does not impose.
                            if slot_i == 0 {
                                overall = overall.max(residual);
                            } else {
                                intrinsic = intrinsic.max(residual);
                            }
                        }
                    }
                }
            }
        }
    }
    (intrinsic / scale, overall / scale)
}

/// The 24 permutations of four indices.
fn index_permutations(indices: [usize; 4]) -> Vec<[usize; 4]> {
    let mut out = Vec::with_capacity(24);
    for i in 0..4 {
        for j in 0..4 {
            if j == i {
                continue;
            }
            for k in 0..4 {
                if k == i || k == j {
                    continue;
                }
                let l = 6 - i - j - k;
                out.push([indices[i], indices[j], indices[k], indices[l]]);
            }
        }
    }
    out
}

/// One first-order FIELD leg at frequency `omega`, solved on the paired form.
///
/// `pub(crate)` so that [`crate::response::dynamic_beta`] (and the optical
/// activity and ROA routes) build their legs with THIS constructor rather
/// than a copy of it. It returns the EVEN half `Z` of the Casida pair, which
/// is what the leg's density, Fock and multiplier are at `+w` and `-w` alike;
/// the odd half `D = w Delta^-1 Z` that the assemblies' rotation products
/// also need is `SignedFirstOrder::time_even` of its rotation (theory
/// §24.10).
#[allow(clippy::too_many_arguments)]
pub(crate) fn field_leg_at_frequency(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    sc: &Matrix,
    sc_t: &Matrix,
    scale: &Matrix,
    field_operators: &[Matrix; 3],
    axis: usize,
    omega: f64,
    config: &ResponseSolverConfig,
) -> Result<(FirstOrderLeg, (bool, f64, Vec<String>))> {
    field_leg_at_frequency_with(
        generated,
        options_scf,
        propagator,
        system,
        sc,
        sc_t,
        scale,
        field_operators,
        axis,
        omega,
        config,
        None,
    )
}

/// [`field_leg_at_frequency`] with an optional time-odd exchange operator:
/// with `Some(odd)` the paired shift is `−ω² (Δ + K⁻)⁻¹`. The leg's density,
/// Fock and multiplier are the even objects either way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn field_leg_at_frequency_with(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    sc: &Matrix,
    sc_t: &Matrix,
    scale: &Matrix,
    field_operators: &[Matrix; 3],
    axis: usize,
    omega: f64,
    config: &ResponseSolverConfig,
    odd: Option<&crate::response::time_odd_exchange::TimeOddExchange>,
) -> Result<(FirstOrderLeg, (bool, f64, Vec<String>))> {
    let omega_squared = omega * omega;
    let rhs = project_occ_virt(propagator, &field_operators[axis])?.scaled(-1.0);
    let solution = {
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let dp_ao = dp.single()?;
            let mut image = cpscf_analytic_kernel_apply(state, potential, options_scf, dp_ao)?;
            if omega_squared != 0.0 {
                match odd {
                    Some(odd) => {
                        image.add_assign(&odd.frequency_shift_ao(omega_squared, &[dp_ao])?[0])?
                    }
                    None => image.add_assign(&frequency_shift_ao(
                        sc,
                        sc_t,
                        scale,
                        omega_squared,
                        dp_ao,
                    )?)?,
                }
            }
            Ok(Density::restricted(image))
        };
        solve(
            system,
            &mut kernel,
            &Amplitude::from_ov_matrices(system, &[&rhs])?,
            &format!("F{axis}(w={omega:.6})"),
            config,
        )?
    };
    let amplitude = solution.amplitudes.to_ov_matrices(system)?.remove(0);
    let density = propagator.amplitudes_to_ao_density(&amplitude)?;
    // The leg's FULL first-order Fock. The frequency shift is part of the
    // OPERATOR that was inverted, not of the Fock the assembly contracts:
    // `F^a = h^a + K[P^a]` is a derivative of the time-independent energy.
    let kernel_image = cpscf_analytic_kernel_apply(
        &generated.electronic_state,
        &mut generated.scc_potential,
        options_scf,
        &density,
    )?;
    let mut fock_ao = field_operators[axis].clone();
    fock_ao.add_assign(&kernel_image)?;
    let fock_mo = propagator.fock_to_mo(&fock_ao)?;
    let norb = propagator.num_orbitals();
    let mut rotation = Matrix::zeros(norb, norb);
    for &v in propagator.virtuals() {
        for &i in propagator.occupied() {
            rotation[(v, i)] = amplitude[(v, i)];
        }
    }
    let leg = FirstOrderLeg::new(
        propagator,
        PerturbationId::ElectricField { axis },
        rotation,
        fock_mo,
        Matrix::zeros(norb, norb),
        density,
    )?;
    Ok((
        leg,
        (
            solution.converged,
            solution.residual,
            solution.warnings.clone(),
        ),
    ))
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "the frequency-dependent second hyperpolarizability requires the {what} on the \
         converged state"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::dynamic_polarizability::dynamic_polarizability;
    use crate::response::second_hyperpolarizability::{
        GammaOptions, static_second_hyperpolarizability_with_options,
    };
    use crate::response::second_order::second_order_pair_response_at_frequency;

    /// WATER, not H2.
    ///
    /// H2 in this basis polarizes along ONE axis, so every non-zero component
    /// of `gamma` is `gamma_zzzz` and every index permutation maps it to
    /// itself: the Kleinman/dispersion residual is then EXACTLY zero at every
    /// frequency and the gate that reads it passes without testing anything.
    /// That is what the first run of these gates measured (`0.000e0` at
    /// `w = 0.00, 0.01, 0.02, 0.03`), and it is why the fixture is a molecule
    /// with three inequivalent axes. Every gate below also asserts
    /// NON-VACUITY explicitly rather than trusting the fixture.
    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.638036, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.638036, 1.136548],
                },
            ],
            0,
        )
        .expect("water")
    }

    /// The largest `|gamma|` among components that are NOT of the form
    /// `gamma_aaaa`, i.e. the part of the tensor index permutations can
    /// actually move. A dispersion gate read on a tensor whose off-diagonal
    /// families vanish is vacuous.
    fn mixed_index_scale(tensor: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
        let mut worst = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        if a == b && b == c && c == d {
                            continue;
                        }
                        worst = worst.max(tensor[a][b][c][d].abs());
                    }
                }
            }
        }
        worst
    }

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// GATE 1 (theory §24.8, "exact" row): all four frequencies zero must
    /// reproduce the STATIC tensor BIT FOR BIT.
    ///
    /// This is an identity and not a tolerance because `w = 0` SKIPS the
    /// frequency term rather than adding an exact zero, and the object tables
    /// are indexed the way the static route indexes them. It says nothing
    /// about the frequency bookkeeping — at `w = 0` every label collapses —
    /// which is why the dispersion gates below exist.
    #[test]
    fn the_static_arguments_reproduce_the_static_gamma_bit_for_bit() {
        let molecule = water();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let statics = static_second_hyperpolarizability_with_options(
            &calculator,
            &molecule,
            &scf,
            &GammaOptions::default(),
        )
        .expect("static gamma");
        let dynamic = dynamic_second_hyperpolarizability(
            &calculator,
            &molecule,
            &scf,
            &GammaFrequencies::static_limit(),
            &DynamicGammaOptions::default(),
        )
        .expect("gamma at zero frequency");
        assert_eq!(
            dynamic.solve_count, 9,
            "the static arguments must spend the SAME nine solves the static route does, or the \
             identity below is a coincidence; spent {}",
            dynamic.solve_count
        );
        let mut worst_bits = 0usize;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let lhs = dynamic.tensor[a][b][c][d];
                        let rhs = statics.tensor[a][b][c][d];
                        if lhs.to_bits() != rhs.to_bits() {
                            worst_bits += 1;
                            assert!(
                                (lhs - rhs).abs() <= 1.0e-12 * statics.max_abs().max(1.0),
                                "gamma[{a}][{b}][{c}][{d}] differs from the static route by \
                                 {:.3e} (not even close, let alone bit-identical)",
                                (lhs - rhs).abs()
                            );
                        }
                    }
                }
            }
        }
        let mixed = mixed_index_scale(&dynamic.tensor);
        println!(
            "gamma static limit: max|gamma| {:.6e}, largest MIXED-index component {mixed:.6e}, \
             isotropic {:.6e}, components differing in any bit: {worst_bits}/81",
            dynamic.max_abs(),
            dynamic.isotropic_average()
        );
        assert!(
            mixed > 1.0e-3 * dynamic.max_abs(),
            "the fixture has no resolvable mixed-index components ({mixed:.3e} against \
             {:.3e}), so every permutation gate on it would be vacuous",
            dynamic.max_abs()
        );
        assert_eq!(
            worst_bits, 0,
            "the static arguments must reproduce the static tensor BIT for bit; {worst_bits} of \
             81 components did not"
        );
        // Kleinman IS a symmetry at zero frequency, and the dispersion
        // measure must say so.
        println!(
            "gamma static limit: Kleinman dispersion {:.3e}, intrinsic {:.3e}",
            dynamic.kleinman_dispersion, dynamic.intrinsic_asymmetry
        );
        assert!(
            dynamic.kleinman_dispersion < 1.0e-8,
            "at zero frequency the Kleinman residual IS an error bar and must be small, got {:.3e}",
            dynamic.kleinman_dispersion
        );
    }

    #[test]
    fn optical_kerr_checks_internal_pairs_at_the_strict_resonance_boundary() {
        let pole = 0.25;
        let window = 0.015625;
        let boundary = 0.5 * (pole - window);
        let shift = 2.0_f64.powi(-14);
        for (incident, admissible) in [
            (0.0625, true),
            (0.140625, false),
            (boundary - shift, true),
            (boundary, true),
            (boundary + shift, false),
        ] {
            let frequencies = GammaFrequencies::optical_kerr(incident);
            frequencies.validate().unwrap();
            assert!(
                frequencies
                    .leg_frequencies()
                    .iter()
                    .all(|w| w.abs() < pole - window)
            );
            let margin = frequencies.resonance_margin(pole, window, true);
            if admissible {
                assert_eq!(margin.unwrap(), pole - 2.0 * incident);
            } else {
                let refusal = margin.unwrap_err().to_string();
                assert!(refusal.contains("second-order pair"), "{refusal}");
                if 2.0 * incident >= pole {
                    assert!(refusal.contains("AT or ABOVE"), "{refusal}");
                } else {
                    assert!(
                        refusal.contains("inside the near-resonant window"),
                        "{refusal}"
                    );
                }
            }
            let damped_margin = frequencies.resonance_margin(pole, window, false).unwrap();
            assert_eq!(damped_margin, (pole - 2.0 * incident).abs());
        }
        println!("Kerr pair preflight: exact half-window boundary {boundary:.10} Eh");
    }

    #[test]
    fn finite_incident_frequencies_can_overflow_the_response_frequency_graph() {
        let error = GammaFrequencies::third_harmonic(9.5e307)
            .validate()
            .unwrap_err();
        assert!(
            error.to_string().contains("output (sum) frequency"),
            "{error}"
        );
        let pair_overflow = GammaFrequencies {
            input: [9.5e307, -9.5e307, -9.5e307],
        };
        assert!(pair_overflow.omega_sigma().is_finite());
        let error = pair_overflow.validate().unwrap_err();
        assert!(error.to_string().contains("second-order pair"), "{error}");
    }

    #[test]
    fn nearby_frequencies_keep_separate_groups_and_signed_pairs() {
        let w = 0.04;
        let near = w + 4.0e-15;
        let plan = FrequencyPlan::new(&GammaFrequencies {
            input: [w, -w, near],
        });
        assert_eq!(plan.groups, [near, w]);
        assert_eq!(plan.slot_group, [0, 1, 1, 0]);
        assert_eq!(plan.slot_frequency, [-near, w, -w, near]);
        assert_ne!(plan.pair_key(0, 1, 0, 2), plan.pair_key(3, 1, 0, 2));
        assert_ne!(plan.pair_key(0, 1, 0, 2), plan.pair_key(0, 2, 0, 2));
        assert_ne!(plan.uu_key(0, 1, 0, 2), plan.uu_key(0, 2, 0, 2));
        assert_eq!(plan.uu_key(0, 1, 0, 2), plan.uu_key(3, 2, 0, 2));

        // Independent scalar paired response at the two input frequencies.
        let response = |frequency: f64| -0.75 / (0.55_f64.powi(2) - frequency.powi(2));
        assert_ne!(response(w), response(near));
        for (slot, &frequency) in plan.slot_frequency.iter().enumerate() {
            assert_eq!(
                response(plan.groups[plan.slot_group[slot]]),
                response(frequency)
            );
        }

        let static_plan = FrequencyPlan::new(&GammaFrequencies {
            input: [-0.0, 0.0, -0.0],
        });
        assert_eq!(static_plan.groups.len(), 1);
        assert!(static_plan.slot_frequency.iter().all(|w| w.to_bits() == 0));
        assert_eq!(
            static_plan.pair_key(0, 1, 2, 1),
            static_plan.pair_key(2, 3, 1, 2)
        );
    }

    /// GATE 2 (theory §24.3, "exact" row): the sum rule and the three
    /// pairing-frequency equalities, plus the object frequencies THG and Kerr
    /// are claimed to have.
    #[test]
    fn the_frequency_bookkeeping_is_asserted_not_assumed() {
        let w = 0.04_f64;
        let thg = GammaFrequencies::third_harmonic(w);
        thg.validate().expect("THG arguments are consistent");
        assert!((thg.omega_sigma() - 3.0 * w).abs() < 1.0e-15);
        let mut thg_objects: Vec<f64> = thg.object_frequencies().iter().map(|(_, w)| *w).collect();
        thg_objects.sort_by(f64::total_cmp);
        thg_objects.dedup_by(|a, b| (*a - *b).abs() < 1.0e-14);
        // theory §24.4: legs at w and 3w, ALL SIX pairs at 2w.
        assert_eq!(thg_objects.len(), 3, "THG objects {thg_objects:?}");
        for (expected, got) in [w, 2.0 * w, 3.0 * w].iter().zip(&thg_objects) {
            assert!((expected - got).abs() < 1.0e-14, "{thg_objects:?}");
        }

        let kerr = GammaFrequencies::optical_kerr(w);
        kerr.validate().expect("Kerr arguments are consistent");
        assert!(kerr.omega_sigma().abs() - w < 1.0e-15);
        let mut kerr_objects: Vec<f64> =
            kerr.object_frequencies().iter().map(|(_, w)| *w).collect();
        kerr_objects.sort_by(f64::total_cmp);
        kerr_objects.dedup_by(|a, b| (*a - *b).abs() < 1.0e-14);
        // theory §24.4: legs all at |w|, pairs at 0 (four) and 2w (two).
        assert_eq!(kerr_objects.len(), 3, "Kerr objects {kerr_objects:?}");
        for (expected, got) in [0.0, w, 2.0 * w].iter().zip(&kerr_objects) {
            assert!((expected - got).abs() < 1.0e-14, "{kerr_objects:?}");
        }
        println!("THG objects {thg_objects:?}, Kerr objects {kerr_objects:?}");

        // A broken sum rule is a refusal, not a rounding.
        let broken = GammaFrequencies { input: [w, w, w] };
        let mut legs = broken.leg_frequencies();
        legs[0] += 1.0;
        assert!(
            (legs.iter().sum::<f64>()).abs() > 1.0e-12,
            "the falsifier must actually break the sum rule"
        );
    }

    /// GATE 3 (theory §24.5, the "violently non-linear" row): the pole of THG
    /// sits at a THIRD of the lowest excitation, and the divergence is
    /// located by BRACKETING rather than by a difference quotient — a step
    /// ratio is meaningless across a pole.
    ///
    /// The prediction comes from the RPA spectrum (an independent object);
    /// the divergence comes from the assembly. That is what makes this a gate
    /// on the frequency bookkeeping, which the static limit cannot test.
    #[test]
    fn the_third_harmonic_pole_sits_at_a_third_of_the_lowest_excitation() {
        let molecule = water();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let mut generated = calculator
            .generate_scf_state(&molecule, scf.clone())
            .expect("SCF");
        let dynamic_options = DynamicPolarizabilityOptions::default();
        let spectrum = rpa_field_spectrum(&mut generated, &scf, 1, &dynamic_options)
            .expect("the lowest RPA root");
        let omega_1 = spectrum.omegas[0];
        println!("water lowest RPA excitation w_I = {omega_1:.6} Eh");

        // Walk TOWARDS w_I/3 from below. |gamma| must grow monotonically and
        // without bound; the last admissible point is the one the resonance
        // guard stops at.
        let options = DynamicGammaOptions {
            near_resonance_window: 1.0e-3,
            ..DynamicGammaOptions::default()
        };
        let mut previous = 0.0_f64;
        let mut last_admissible = 0.0_f64;
        for fraction in [0.20_f64, 0.50, 0.80, 0.95, 0.995] {
            let omega = fraction * omega_1 / 3.0;
            match dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &GammaFrequencies::third_harmonic(omega),
                &options,
            ) {
                Ok(result) => {
                    let magnitude = result.max_abs();
                    println!(
                        "THG w = {omega:.6} ({:.1}% of w_I/3): max|gamma| {:.6e}, margin {:.3e}, \
                         Kleinman dispersion {:.3e}, intrinsic {:.3e}, {} solves",
                        fraction * 100.0,
                        magnitude,
                        result.resonance_margin.unwrap_or(f64::NAN),
                        result.kleinman_dispersion,
                        result.intrinsic_asymmetry,
                        result.solve_count
                    );
                    assert!(
                        magnitude > previous,
                        "|gamma| must GROW as the three-photon resonance is approached: \
                         {magnitude:.6e} after {previous:.6e}"
                    );
                    // The permutations that ARE a symmetry at THG arguments
                    // (the three input legs share w) must hold at every
                    // frequency — this one is a gate, not a dispersion report.
                    assert!(
                        result.intrinsic_asymmetry < 1.0e-8,
                        "the intrinsic permutation symmetry of THG broke at w = {omega:.6}: \
                         {:.3e}",
                        result.intrinsic_asymmetry
                    );
                    previous = magnitude;
                    last_admissible = omega;
                }
                Err(error) => {
                    let message = error.to_string();
                    assert!(
                        message.contains("near-resonant"),
                        "a refusal here must name the resonance: {message}"
                    );
                    println!("THG w = {omega:.6}: refused, {message}");
                    break;
                }
            }
        }
        assert!(
            last_admissible > 0.0,
            "no THG point was admissible; the scan tested nothing"
        );
        // The divergence is BRACKETED: the largest admissible frequency must
        // be within the guard window of w_I/3, i.e. the pole really is there
        // and not somewhere else.
        let pole = omega_1 / 3.0;
        println!(
            "THG pole predicted at w_I/3 = {pole:.6} Eh; last admissible w = {last_admissible:.6}"
        );
        assert!(
            last_admissible < pole,
            "the scan walked past the predicted pole without the guard firing"
        );
        assert!(
            pole - last_admissible < 0.06 * pole,
            "the last admissible point is {:.3e} below the predicted pole, which is too far to \
             call the divergence located",
            pole - last_admissible
        );
    }

    /// GATE 4 (theory §24.6): the Kleinman residual is a DISPERSION measure
    /// at finite frequency — it must GROW with the frequency, and it must not
    /// be used as an error tolerance.
    #[test]
    fn the_kleinman_residual_measures_dispersion_and_grows_with_the_frequency() {
        let molecule = water();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let options = DynamicGammaOptions::default();
        let mut previous = -1.0_f64;
        for omega in [0.0_f64, 0.01, 0.02, 0.03] {
            let result = dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &GammaFrequencies::third_harmonic(omega),
                &options,
            )
            .expect("THG below resonance");
            let mixed = mixed_index_scale(&result.tensor);
            println!(
                "THG w = {omega:.4}: Kleinman dispersion {:.6e}, input-leg residual {:.3e}, \
                 output-leg residual {:.3e}, isotropic gamma {:.6e}, mixed-index scale \
                 {mixed:.3e}",
                result.kleinman_dispersion,
                result.intrinsic_asymmetry,
                result.overall_permutation_residual,
                result.isotropic_average()
            );
            assert!(
                mixed > 1.0e-3 * result.max_abs(),
                "vacuous fixture: no resolvable mixed-index component at w = {omega}"
            );
            assert!(
                result.kleinman_dispersion >= previous,
                "the dispersion measure must grow with the frequency: {:.3e} after {:.3e}",
                result.kleinman_dispersion,
                previous
            );
            assert!(
                result.intrinsic_asymmetry < 1.0e-8,
                "the INPUT-leg permutation symmetry is a gate at every frequency: {:.3e}",
                result.intrinsic_asymmetry
            );
            if omega == 0.0 {
                assert!(
                    result.kleinman_dispersion < 1.0e-8,
                    "at zero frequency Kleinman IS a symmetry: {:.3e}",
                    result.kleinman_dispersion
                );
            }
            previous = result.kleinman_dispersion;
        }
        assert!(
            previous > 1.0e-6,
            "the dispersion measure never became resolvable ({previous:.3e}); either the \
             frequency is not reaching the assembly or the fixture is too symmetric for this \
             gate to say anything"
        );
    }

    /// GATE 7 (theory §24.6, §24.10.6): the LOSSLESS overall permutation
    /// symmetry — the one the `2n+2` assembly does NOT impose — measured
    /// where it is testable within one call, and now GATED at the solver
    /// floor.
    ///
    /// It is testable within one call only when an INPUT leg carries the
    /// same SIGNED frequency as the output leg, and of the four processes
    /// only the optical Kerr effect does that (`(-w; w, w, -w)`: slot 0 and
    /// slot 3 both at `-w`). THG `(-3w; w, w, w)` and dc-Kerr `(-w; w, 0, 0)`
    /// have no such pair, so their output-leg residual is EXACTLY zero for
    /// want of anything to compare — "untested", not "passing"; GATE 9 tests
    /// them ACROSS calls.
    ///
    /// # Before and after signed dynamic-response legs
    ///
    /// Before, the Kerr residual grew as `w^2` — 2.844e-8, 1.145e-7,
    /// 4.692e-7, 2.059e-6 at `w = 0.005, 0.01, 0.02, 0.04` (ratios 4.03,
    /// 4.10, 4.39) — the internal symptom of the `O(w^2)` defect of theory
    /// §24.9. The exact fourth derivative of a scalar quasi-energy IS
    /// symmetric under permuting the four (index, frequency) pairs, so with
    /// the signed legs the residual must fall to what the pair solves leave,
    /// at EVERY frequency of the ladder, and must no longer grow with `w`.
    /// Measured after: 9.3e-16, 5.3e-16, 7.0e-16, 9.7e-16 — machine
    /// precision, flat in `w` (the pair solves converge to ~2e-15 on this
    /// fixture). The bound `1e-11` sits four decades under the smallest
    /// pre-repair value and four above the measurement.
    #[test]
    fn the_output_leg_permutation_holds_at_the_solver_floor() {
        let molecule = water();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let options = DynamicGammaOptions::default();
        // THG and dc-Kerr: no input leg shares the output's signed frequency,
        // so there is nothing to compare and the number is an exact zero.
        for frequencies in [
            GammaFrequencies::third_harmonic(0.03),
            GammaFrequencies::dc_kerr(0.03),
        ] {
            let result = dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &frequencies,
                &options,
            )
            .expect("off resonance");
            assert_eq!(
                result.overall_permutation_residual,
                0.0,
                "{} has no input leg at the output frequency, so the output-leg residual \
                 must be an exact zero rather than a small number that looks like evidence",
                frequencies.label()
            );
        }
        // The optical Kerr effect: at the solver floor at every w.
        let mut measured: Vec<(f64, f64, f64)> = Vec::new();
        for omega in [0.005_f64, 0.01, 0.02, 0.04] {
            let result = dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &GammaFrequencies::optical_kerr(omega),
                &options,
            )
            .expect("Kerr off resonance");
            assert!(
                result.intrinsic_asymmetry < 1.0e-8,
                "the INPUT-leg swap (slots 1 and 2, both at +w) stays a gate for Kerr: \
                 {:.3e}",
                result.intrinsic_asymmetry
            );
            println!(
                "Kerr w = {omega:.4}: output-leg residual {:.3e}, input-leg residual {:.3e}, \
                 max|gamma| {:.6e}, worst CG residual {:.3e}, {} solves",
                result.overall_permutation_residual,
                result.intrinsic_asymmetry,
                result.max_abs(),
                result.max_cg_residual,
                result.solve_count
            );
            assert_eq!(
                result.solve_count, 18,
                "the Kerr arguments spend 3 leg solves and 15 pair solves (theory 24.10.5)"
            );
            measured.push((
                omega,
                result.overall_permutation_residual,
                result.max_cg_residual,
            ));
        }
        for (omega, residual, cg) in &measured {
            assert!(
                *residual <= 1.0e-11,
                "Kerr w = {omega}: the lossless overall permutation residual {residual:.3e} is \
                 above the solver floor (worst CG residual {cg:.3e}); the signed legs of theory \
                 24.10 no longer close the O(w^2) asymmetry"
            );
        }
    }

    /// GATE 9 (theory §24.10.6): the lossless overall permutation symmetry
    /// ACROSS processes. Permuting two (index, frequency) legs of
    /// `gamma(-w_sigma; w1, w2, w3)` gives the SAME number at DIFFERENT
    /// arguments, computed by a different set of pairs, UU blocks and signs:
    ///
    /// ```text
    ///   gamma_abcd(-3w;  w,  w, w)  = gamma_bacd( w; -3w, w, w)     (THG, slot 0 <-> 1)
    ///   gamma_abcd(-w;   w,  0, 0)  = gamma_bacd( w;  -w, 0, 0)     (dc-Kerr, slot 0 <-> 1)
    ///   gamma_abcd(-w;   w,  0, 0)  = gamma_cbad( 0;  w, -w, 0)     (dc-Kerr, slot 0 <-> 2)
    ///   gamma_abcd(-w;   w,  w, -w) = gamma_bacd( w; -w, w, -w)     (Kerr, slot 0 <-> 1)
    /// ```
    ///
    /// Before signed dynamic-response legs every one of these carried the `O(w^2)` defect, and
    /// THG and dc-Kerr had no internal check that could see it. Now each must
    /// hold at the solver floor: measured at `w = 0.03` 1.0e-15, 4.7e-16,
    /// 1.9e-15 and 4.6e-16 relative, across calls that spend different pair
    /// sets (THG 15 + 21 solves, dc-Kerr 24 + 24 and 24 + 30, Kerr 18 + 18).
    #[test]
    fn the_processes_are_one_object_under_the_lossless_permutation() {
        let molecule = water();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let options = DynamicGammaOptions::default();
        let w = 0.03_f64;
        let run = |input: [f64; 3]| {
            dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &GammaFrequencies { input },
                &options,
            )
            .expect("off resonance")
        };
        // (process, arguments, permuted arguments, the slot pair exchanged)
        let cases: [(&str, [f64; 3], [f64; 3], (usize, usize)); 4] = [
            ("THG", [w, w, w], [-3.0 * w, w, w], (0, 1)),
            ("dc-Kerr", [w, 0.0, 0.0], [-w, 0.0, 0.0], (0, 1)),
            ("dc-Kerr", [w, 0.0, 0.0], [w, -w, 0.0], (0, 2)),
            ("Kerr", [w, w, -w], [-w, w, -w], (0, 1)),
        ];
        for (process, input, permuted_input, (s, t)) in cases {
            let reference = run(input);
            let permuted = run(permuted_input);
            // The permuted call's slot frequencies are the reference's with
            // slots s and t exchanged.
            let (legs, permuted_legs) = (
                reference.frequencies.leg_frequencies(),
                permuted.frequencies.leg_frequencies(),
            );
            let mut swapped = legs;
            swapped.swap(s, t);
            for slot in 0..4 {
                assert!(
                    (swapped[slot] - permuted_legs[slot]).abs() < 1.0e-15,
                    "{process}: the permuted arguments are not the slot swap ({legs:?} -> \
                     {permuted_legs:?})"
                );
            }
            let scale = reference.max_abs();
            let mut worst = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        for d in 0..3 {
                            let axes = [a, b, c, d];
                            let mut p = axes;
                            p.swap(s, t);
                            worst = worst.max(
                                (reference.tensor[a][b][c][d]
                                    - permuted.tensor[p[0]][p[1]][p[2]][p[3]])
                                    .abs(),
                            );
                        }
                    }
                }
            }
            println!(
                "{process} {} vs {}: slot {s} <-> {t}, worst |gamma - gamma_perm| {:.3e} \
                 relative (max|gamma| {scale:.6e}, solves {} + {})",
                reference.frequencies.label(),
                permuted.frequencies.label(),
                worst / scale,
                reference.solve_count,
                permuted.solve_count
            );
            assert!(scale > 1.0, "vacuous fixture: max|gamma| = {scale:.3e}");
            assert!(
                worst <= 1.0e-11 * scale,
                "{process}: the lossless overall permutation across calls fails at \
                 {:.3e} relative",
                worst / scale
            );
        }
    }

    /// An SCF tight enough that a SECOND field difference is truncation-
    /// dominated rather than noise-dominated.
    ///
    /// The second difference divides by `h^2`, so a converged-density wobble
    /// of `d` reaches the comparison as `d / h^2` — at `h = 4e-3` that is an
    /// amplification of 6e4. The default tolerances would put that wobble at
    /// the same size as the truncation error and the Richardson ratio would
    /// read as noise. Same tolerances `second_hyperpolarizability`'s own
    /// field-difference gate uses, and for the same reason.
    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        options
    }

    /// `alpha_{ab}(w)` at a FINITE static field — the oracle's only ingredient.
    ///
    /// Nothing here is an extension of the model: `dynamic_polarizability`
    /// already accepts a field-polarised reference (the static field enters
    /// the SCF, the oscillating one is the response), and the dipole RHS is
    /// field-independent. `w = 0` returns the static CPSCF tensor, which is
    /// what lets the calibration leg of the gate below use the SAME code path
    /// as the frequency leg.
    fn alpha_at_field(molecule: &Molecule, field: [f64; 3], omega: f64) -> [[f64; 3]; 3] {
        let mut options = tight_options();
        options.electric_field = if field == [0.0; 3] { None } else { Some(field) };
        let mut generated = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("finite-field SCF");
        let solver = ResponseSolverConfig::default();
        let alpha = dynamic_polarizability(&mut generated, &options, &solver, &[omega])
            .expect("alpha(omega) at a finite field")
            .remove(0);
        assert!(
            alpha.converged,
            "alpha(w = {omega}) at field {field:?} did not converge; the oracle would be \
             differencing unconverged numbers"
        );
        alpha.tensor
    }

    /// `d^2 alpha_{ab}(w) / dF_c dF_d` by central differences: the 3-point
    /// stencil on the diagonal `(c == d)` and the 4-point cross stencil off
    /// it. Finite differences, inside a test, as an ORACLE — never a
    /// production value.
    fn second_field_difference_of_alpha(
        molecule: &Molecule,
        omega: f64,
        step: f64,
    ) -> [[[[f64; 3]; 3]; 3]; 3] {
        let centre = alpha_at_field(molecule, [0.0; 3], omega);
        let mut out = [[[[0.0_f64; 3]; 3]; 3]; 3];
        let displaced = |signs: [f64; 3]| -> [[f64; 3]; 3] {
            alpha_at_field(
                molecule,
                [signs[0] * step, signs[1] * step, signs[2] * step],
                omega,
            )
        };
        for c in 0..3 {
            let mut plus = [0.0; 3];
            plus[c] = 1.0;
            let mut minus = [0.0; 3];
            minus[c] = -1.0;
            let (up, down) = (displaced(plus), displaced(minus));
            for a in 0..3 {
                for b in 0..3 {
                    out[a][b][c][c] = (up[a][b] - 2.0 * centre[a][b] + down[a][b]) / (step * step);
                }
            }
            for d in (c + 1)..3 {
                let mut pp = [0.0; 3];
                pp[c] = 1.0;
                pp[d] = 1.0;
                let mut pm = [0.0; 3];
                pm[c] = 1.0;
                pm[d] = -1.0;
                let mut mp = [0.0; 3];
                mp[c] = -1.0;
                mp[d] = 1.0;
                let mut mm = [0.0; 3];
                mm[c] = -1.0;
                mm[d] = -1.0;
                let (a_pp, a_pm, a_mp, a_mm) =
                    (displaced(pp), displaced(pm), displaced(mp), displaced(mm));
                for a in 0..3 {
                    for b in 0..3 {
                        let mixed = (a_pp[a][b] - a_pm[a][b] - a_mp[a][b] + a_mm[a][b])
                            / (4.0 * step * step);
                        out[a][b][c][d] = mixed;
                        out[a][b][d][c] = mixed;
                    }
                }
            }
        }
        out
    }

    /// One `(analytic, oracle)` comparison at one set of arguments: the
    /// difference sequence's own convergence order, and the gap to its
    /// Richardson extrapolant.
    ///
    /// Returned as `(ratio, gap_relative)`. The two are deliberately
    /// separate questions — see [`the_dc_kerr_oracle_localises_the_o_w2_defect`].
    fn oracle_against(
        molecule: &Molecule,
        analytic: &DynamicHyperpolarizability,
        omega: f64,
        step: f64,
    ) -> (f64, f64, (usize, usize, usize, usize), f64, f64) {
        let scale = analytic.max_abs();
        let coarse = second_field_difference_of_alpha(molecule, omega, step);
        let middle = second_field_difference_of_alpha(molecule, omega, step / 2.0);
        let fine = second_field_difference_of_alpha(molecule, omega, step / 4.0);
        // The component whose truncation coefficient dominates, chosen by the
        // FIRST difference of the sequence and then HELD FIXED. A maximum
        // taken independently at each step is not a smooth function of `h`:
        // when the arg-max moves, its ratio is not the ratio of any one
        // error. That is not hypothetical — the first version of this gate
        // read 3.997 where the component happened to stay put and 3.498 where
        // it switched, and the second number was about the metric rather than
        // about the physics.
        let mut pivot = (0, 0, 0, 0);
        let mut first = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let delta = (coarse[a][b][c][d] - middle[a][b][c][d]).abs();
                        if delta > first {
                            first = delta;
                            pivot = (a, b, c, d);
                        }
                    }
                }
            }
        }
        let (pa, pb, pc, pd) = pivot;
        let second = (middle[pa][pb][pc][pd] - fine[pa][pb][pc][pd]).abs();
        assert!(
            second > 0.0,
            "the difference sequence stopped moving at w = {omega}; there is no order to \
             measure"
        );
        let mut gap = 0.0_f64;
        let mut gap_at = (0, 0, 0, 0);
        let mut gap_extrapolant = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let extrapolated = (4.0 * fine[a][b][c][d] - middle[a][b][c][d]) / 3.0;
                        let difference = (analytic.tensor[a][b][c][d] - extrapolated).abs();
                        if difference > gap {
                            gap = difference;
                            gap_at = (a, b, c, d);
                            gap_extrapolant = extrapolated;
                        }
                    }
                }
            }
        }
        (
            first / second,
            gap / scale,
            gap_at,
            analytic.tensor[gap_at.0][gap_at.1][gap_at.2][gap_at.3],
            gap_extrapolant,
        )
    }

    /// GATE 8 (theory §24.8, row 3; §24.10): the dc-Kerr arguments
    /// `gamma(-w; w, 0, 0)` against the SECOND FIELD DIFFERENCE of the
    /// analytic `alpha(w)` — the independent oracle that located the
    /// `O(w^2)` defect of theory §24.9 and is now the acceptance gate of its
    /// repair (signed dynamic-response legs).
    ///
    /// # What the oracle is
    ///
    /// `alpha(w)` is a converged quantity the crate produces by an
    /// INDEPENDENT route, its second derivative in a static field is
    /// `gamma(-w; w, 0, 0)` by the definition of the expansion
    ///
    /// ```text
    ///   alpha_{ab}(w; F) = alpha_{ab}(w) + beta_{abc}(-w; w, 0) F_c
    ///                    + (1/2) gamma_{abcd}(-w; w, 0, 0) F_c F_d + ...
    /// ```
    ///
    /// and the probe is the static FIELD, which is smooth even though the
    /// frequency argument is not — so the Richardson ratio applies to the
    /// field step and says nothing about `w` (theory §24.8's regime column).
    /// The oracle shares the crate's FIRST-order frequency machinery (three
    /// paired solves of `Z` per field) and nothing else, which is why it is
    /// valid: the first-order density that couples to a static field is the
    /// `Z` combination (theory §24.10.3).
    ///
    /// # Two questions, kept apart
    ///
    /// 1. **Is the difference converging, and at what order?** Measured
    ///    WITHOUT the analytic value, as the sequence's own self-convergence
    ///    `|D(h) - D(h/2)| / |D(h/2) - D(h/4)| -> 4` on one held-fixed
    ///    component. If the analytic tensor were wrong this would still read
    ///    4.
    /// 2. **Does it converge to the analytic tensor?** The gap to the
    ///    Richardson extrapolant `(4 D(h/4) - D(h/2)) / 3`.
    ///
    /// # Before and after signed dynamic-response legs
    ///
    /// Before, every leg entered the assembly as `Z` alone and every pair
    /// without its odd sector, and the gap grew as `w^2` above the static
    /// floor: 1.741e-6 at `w = 0`, 1.828e-4 at 0.01, 7.318e-4 at 0.02,
    /// 2.937e-3 at 0.04 (ratios 4.004, 4.013 on doubling `w`), with the
    /// self-convergence 3.9963 at every frequency. Now the gap must sit at
    /// the static floor at EVERY frequency of the ladder — the same bound the
    /// `w = 0` calibration leg has always had to meet, and no growth with
    /// `w`. Measured after: 1.741e-6, 1.741e-6, 1.740e-6, 1.739e-6, 1.734e-6
    /// at `w = 0, 0.005, 0.01, 0.02, 0.04` (1.00 x the floor, the worst
    /// component now `gamma_yyyy` at every `w`, the extrapolation floor's own
    /// component; the pre-repair worst, `gamma_zzzz` at `w = 0.04`, moved
    /// from 30.6143 to 30.7042 against an extrapolant of 30.7042).
    #[test]
    fn the_dc_kerr_oracle_closes_at_every_frequency() {
        let molecule = water();
        let calculator = calculator();
        let scf = tight_options();
        let options = DynamicGammaOptions::default();
        let step = 8.0e-3_f64;
        let mut gaps: Vec<(f64, f64)> = Vec::new();
        for omega in [0.0_f64, 0.005, 0.01, 0.02, 0.04] {
            let analytic = dynamic_second_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &GammaFrequencies::dc_kerr(omega),
                &options,
            )
            .expect("dc-Kerr off resonance");
            let scale = analytic.max_abs();
            assert!(
                scale > 1.0,
                "vacuous fixture: |gamma|max = {scale:.3e} at w = {omega}"
            );
            // Non-vacuity of the MIXED half specifically: the diagonal
            // `(c, c)` stencil and the cross `(c, d)` stencil are different
            // formulas, and a comparison in which every cross component is a
            // symmetry zero would test only half the oracle.
            let mut mixed_scale = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        for d in 0..3 {
                            if c != d {
                                mixed_scale = mixed_scale.max(analytic.tensor[a][b][c][d].abs());
                            }
                        }
                    }
                }
            }
            assert!(
                mixed_scale > 1.0e-3 * scale,
                "the cross stencil has nothing to compare at w = {omega}: the largest \
                 off-diagonal static-leg component is {mixed_scale:.3e} against a tensor \
                 scale of {scale:.3e}"
            );
            let (ratio, relative, at, analytic_value, extrapolant) =
                oracle_against(&molecule, &analytic, omega, step);
            println!(
                "dc-Kerr w = {omega:.4}: self-convergence ratio {ratio:.4}; gap to the \
                 Richardson extrapolant {relative:.3e} relative, worst at \
                 gamma[{}][{}][{}][{}] (analytic {analytic_value:+.8e}, extrapolant \
                 {extrapolant:+.8e}); |gamma|max {scale:.6e}, {} solves",
                at.0, at.1, at.2, at.3, analytic.solve_count
            );
            // GATE: the comparison must BE an O(h^2) comparison, at every
            // frequency, or the gap beside it is not evidence.
            assert!(
                (3.5..=4.5).contains(&ratio),
                "dc-Kerr w = {omega}: the difference sequence converges at ratio {ratio:.4}, \
                 outside [3.5, 4.5], so it is not the O(h^2) rule it is supposed to be and \
                 the gap is not evidence about the assembly - diagnose it, do not widen the \
                 window"
            );
            // GATE: at every frequency the two routes are the SAME quantity
            // and must agree to the extrapolation floor — the bound the
            // static calibration leg has always carried.
            assert!(
                relative <= 1.0e-5,
                "dc-Kerr w = {omega}: the analytic gamma disagrees with the alpha(w) oracle by \
                 {relative:.3e} relative, above the extrapolation floor. At w = 0 that is the \
                 stencil, the sign convention or the factor 1/2; at w > 0 it is the signed \
                 legs of theory 24.10"
            );
            gaps.push((omega, relative));
        }
        // No w^2 law left: every finite-frequency gap stays within a small
        // factor of the static floor instead of growing by 4 per doubling.
        let floor = gaps[0].1;
        for (omega, gap) in &gaps[1..] {
            println!(
                "  w = {omega:.4}: gap {gap:.3e} = {:.2} x the static floor {floor:.3e}",
                gap / floor
            );
            assert!(
                *gap <= 1.5 * floor.max(1.0e-9),
                "dc-Kerr w = {omega}: the gap {gap:.3e} is not at the static floor \
                 {floor:.3e}"
            );
        }
    }

    /// A deterministic filler for the algebraic identities below.
    struct Filler(u64);

    impl Filler {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        }

        fn block(&mut self, n: usize, rows: &[usize], cols: &[usize]) -> Matrix {
            let mut out = Matrix::zeros(n, n);
            for &r in rows {
                for &c in cols {
                    out[(r, c)] = self.next();
                }
            }
            out
        }

        fn symmetric_block(&mut self, n: usize, index: &[usize]) -> Matrix {
            let mut out = Matrix::zeros(n, n);
            for (p, &r) in index.iter().enumerate() {
                for &c in &index[p..] {
                    let value = self.next();
                    out[(r, c)] = value;
                    out[(c, r)] = value;
                }
            }
            out
        }

        fn antisymmetric_block(&mut self, n: usize, index: &[usize]) -> Matrix {
            let mut out = Matrix::zeros(n, n);
            for (p, &r) in index.iter().enumerate() {
                for &c in &index[p + 1..] {
                    let value = self.next();
                    out[(r, c)] = value;
                    out[(c, r)] = -value;
                }
            }
            out
        }
    }

    fn sum(a: &Matrix, b: &Matrix, sign: f64) -> Matrix {
        let mut out = a.clone();
        out.add_scaled_assign(b, sign).expect("shape");
        out
    }

    /// Signed dynamic-response legs (theory (24.18)–(24.24)): the EVEN assembly plus the odd
    /// corrections IS the literal ket/bra substitution — every `U^x` of the
    /// static table replaced by the ket `X = Z + D`, every `U^{xᴴ}` by the
    /// bra `Yᵀ = (Z − D)ᵀ`, every `δU` by `Z^δ + D^δ` and every `δUᴴ` by
    /// `(Z^δ − D^δ)ᵀ`, the multiplier by the full (non-symmetric) ket one.
    ///
    /// The decomposition into symmetric and antisymmetric parts is where a
    /// sign would hide, so it is checked against the literal form on random
    /// objects with every block populated: the pairing term, the `2n+1`
    /// per-slot term `dynamic_beta` adds, and the symmetric `P_UU` block.
    #[test]
    fn the_odd_pairing_correction_is_the_ket_bra_substitution() {
        use crate::response::assembly_2np2::pairing_term;
        let molecule = water();
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = false;
        let generated = calculator()
            .generate_scf_state(&molecule, scf)
            .expect("SCF");
        let (propagator, _) = restricted_system(&generated).expect("system");
        let n = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let all: Vec<usize> = (0..n).collect();
        let f = &propagator.occupations;
        let mut fill = Filler(0x7d4_0000_0024);
        let leg = |fill: &mut Filler| FirstOrderLeg {
            id: PerturbationId::ElectricField { axis: 1 },
            rotation: fill.block(n, &virtuals, &occupied),
            fock_mo: fill.symmetric_block(n, &all),
            overlap_mo: Matrix::zeros(n, n),
            multiplier_mo: fill.symmetric_block(n, &occupied),
            density: fill.symmetric_block(n, &all),
        };
        let leg_k = leg(&mut fill);
        let leg_l = leg(&mut fill);
        let d_k = fill.block(n, &virtuals, &occupied);
        let d_l = fill.block(n, &virtuals, &occupied);
        // The variation: Z^δ (vo + symmetric oo), D^δ (vo + antisymmetric
        // oo), the symmetric and antisymmetric halves of the ket multiplier.
        let mut z_delta = fill.block(n, &virtuals, &occupied);
        z_delta
            .add_assign(&fill.symmetric_block(n, &occupied))
            .expect("Z oo");
        let mut d_delta = fill.block(n, &virtuals, &occupied);
        d_delta
            .add_assign(&fill.antisymmetric_block(n, &occupied))
            .expect("D oo");
        let variation = VariationObjects {
            rotation: z_delta.clone(),
            multiplier_mo: fill.symmetric_block(n, &occupied),
            density: fill.symmetric_block(n, &all),
            fock_mo: fill.symmetric_block(n, &all),
            status: SolveStatus::clean(),
        };
        let odd = OddVariation {
            rotation: d_delta.clone(),
            multiplier_mo: fill.antisymmetric_block(n, &occupied),
        };
        let g_kl = fill.symmetric_block(n, &all);
        let mut g = |_: &Matrix, _: &Matrix| -> Result<Matrix> { Ok(g_kl.clone()) };

        let even = pairing_term(&propagator, &variation, &leg_k, &leg_l, &mut g).expect("even");
        let correction = odd_pairing_correction(
            &propagator,
            &variation,
            Some(&odd),
            &leg_k,
            &d_k,
            &leg_l,
            &d_l,
        )
        .expect("correction");

        // The literal ket/bra form of theory §6.3's seven terms.
        let (x_k, y_k) = (
            sum(&leg_k.rotation, &d_k, 1.0),
            sum(&leg_k.rotation, &d_k, -1.0),
        );
        let (x_l, y_l) = (
            sum(&leg_l.rotation, &d_l, 1.0),
            sum(&leg_l.rotation, &d_l, -1.0),
        );
        let (x_d, y_d) = (sum(&z_delta, &d_delta, 1.0), sum(&z_delta, &d_delta, -1.0));
        let ket_multiplier = sum(&variation.multiplier_mo, &odd.multiplier_mo, 1.0);
        // P_UU of (a, b) with kets X and bras Y: X_a f Y_bᵀ + X_b f Y_aᵀ.
        let uu = |xa: &Matrix, ya: &Matrix, xb: &Matrix, yb: &Matrix| -> Matrix {
            let mut out = scale_columns_test(xa, f).mul(&yb.transpose()).expect("uu");
            out.add_assign(&scale_columns_test(xb, f).mul(&ya.transpose()).expect("uu"))
                .expect("uu");
            out
        };
        let tr = |a: &Matrix, b: &Matrix| trace_ab(a, b, "test").expect("trace");
        // Y_aᵀ X_b + Y_bᵀ X_a with the multiplier on the left.
        let cross = |ya: &Matrix, xb: &Matrix, yb: &Matrix, xa: &Matrix| -> Matrix {
            sum(
                &ya.transpose().mul(xb).expect("cross"),
                &yb.transpose().mul(xa).expect("cross"),
                1.0,
            )
        };
        let literal = tr(&leg_k.fock_mo, &uu(&x_l, &y_l, &x_d, &y_d))
            + tr(&leg_l.fock_mo, &uu(&x_k, &y_k, &x_d, &y_d))
            + tr(&variation.fock_mo, &uu(&x_k, &y_k, &x_l, &y_l))
            + tr(&variation.density, &g_kl)
            - tr(
                &scale_rows(&leg_k.multiplier_mo, f),
                &cross(&y_l, &x_d, &y_d, &x_l),
            )
            - tr(
                &scale_rows(&leg_l.multiplier_mo, f),
                &cross(&y_k, &x_d, &y_d, &x_k),
            )
            - tr(
                &scale_rows(&ket_multiplier, f),
                &cross(&y_k, &x_l, &y_l, &x_k),
            );
        let gap = (even + correction - literal).abs();
        println!(
            "pairing term: even {even:+.10e}, odd correction {correction:+.10e}, literal \
             ket/bra {literal:+.10e}, gap {gap:.3e}"
        );
        assert!(
            correction.abs() > 1.0e-3 * literal.abs(),
            "the odd correction is numerically zero on random data, so the identity is vacuous"
        );
        assert!(
            gap <= 1.0e-13 * literal.abs().max(1.0),
            "even pairing term + odd correction is not the ket/bra substitution: {gap:.3e}"
        );

        // The 2n+1 per-slot term dynamic_beta adds: Tr(F^i P^(jk)_UU) minus
        // the constraint trace of slot i, with kets and bras.
        let even_slot = tr(
            &leg_k.fock_mo,
            &uu(&leg_l.rotation, &leg_l.rotation, &z_delta, &z_delta),
        ) - tr(
            &scale_rows(&leg_k.multiplier_mo, f),
            &cross(&leg_l.rotation, &z_delta, &z_delta, &leg_l.rotation),
        );
        let literal_slot = tr(&leg_k.fock_mo, &uu(&x_l, &y_l, &x_d, &y_d))
            - tr(
                &scale_rows(&leg_k.multiplier_mo, f),
                &cross(&y_l, &x_d, &y_d, &x_l),
            );
        let odd_slot = odd_odd_trace(
            &propagator,
            &leg_k.fock_mo,
            &leg_k.multiplier_mo,
            &d_l,
            &d_delta,
        )
        .expect("odd slot");
        let slot_gap = (even_slot + odd_slot - literal_slot).abs();
        println!("2n+1 slot term: gap {slot_gap:.3e} on {literal_slot:+.6e}");
        assert!(slot_gap <= 1.0e-13 * literal_slot.abs().max(1.0));

        // The symmetric part of the ket/bra P_UU is the even block minus DD.
        let ket_bra = uu(&x_k, &y_k, &x_l, &y_l);
        let mut expected = uu(
            &leg_k.rotation,
            &leg_k.rotation,
            &leg_l.rotation,
            &leg_l.rotation,
        );
        expected
            .add_scaled_assign(&density_uu_core(&d_k, &d_l, f).expect("DD"), -1.0)
            .expect("shape");
        let mut uu_gap = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                let sym = 0.5 * (ket_bra[(r, c)] + ket_bra[(c, r)]);
                uu_gap = uu_gap.max((sym - expected[(r, c)]).abs());
            }
        }
        println!("symmetric P_UU: gap {uu_gap:.3e}");
        assert!(uu_gap <= 1.0e-15 * expected.max_abs().max(1.0) * 10.0);
    }

    /// `M · diag(d)`.
    fn scale_columns_test(m: &Matrix, d: &[f64]) -> Matrix {
        let mut out = m.clone();
        for r in 0..out.nrows() {
            for c in 0..out.ncols() {
                out[(r, c)] *= d[c];
            }
        }
        out
    }

    /// Signed dynamic-response legs cross-gate against Raman optical activity (theory §24.10.4 against §27.2): a
    /// pair of one STATIC and one DYNAMIC field leg through the new
    /// dynamic-dynamic path is the static-dynamic pair of
    /// `second_order_pair_response_static_dynamic` (whose `𝔰^a` is zero for
    /// a field leg) — the even amplitude, the symmetric second-order density
    /// and the odd rotation, element by element. Two derivations, written
    /// apart, meeting where they overlap.
    #[test]
    fn the_dynamic_pair_with_a_static_leg_is_the_static_dynamic_pair() {
        use crate::response::second_order::second_order_pair_response_static_dynamic;
        let molecule = water();
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = false;
        let mut generated = calculator()
            .generate_scf_state(&molecule, scf.clone())
            .expect("SCF");
        let solver = ResponseSolverConfig::default();
        let density_total = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let field_operators =
            field_coupling_operators(&mut generated.scc_potential, &density_total).expect("h^F");
        let (propagator, system) = restricted_system(&generated).expect("system");
        let overlap = generated
            .electronic_state
            .overlap
            .as_ref()
            .expect("overlap")
            .clone();
        let sc = overlap.mul(&propagator.orbital_coefficients).expect("SC");
        let sc_t = sc.transpose();
        let scale = frequency_shift_scale(&propagator).expect("scale");
        let omega = 0.03_f64;
        let mut leg_at = |axis: usize, w: f64| {
            field_leg_at_frequency(
                &mut generated,
                &scf,
                &propagator,
                &system,
                &sc,
                &sc_t,
                &scale,
                &field_operators,
                axis,
                w,
                &solver,
            )
            .expect("leg")
            .0
        };
        let static_leg = leg_at(0, 0.0);
        let dynamic_leg = leg_at(2, omega);
        let signed_static =
            SignedFirstOrder::time_even(&propagator, &static_leg.rotation, 0.0).expect("static");
        let signed_dynamic = SignedFirstOrder::time_even(&propagator, &dynamic_leg.rotation, omega)
            .expect("dynamic");
        let frozen = frozen_pair_objects(
            None,
            static_leg.id,
            dynamic_leg.id,
            &static_leg.density,
            &dynamic_leg.density,
        )
        .expect("frozen");
        let reference = second_order_pair_response_static_dynamic(
            &mut generated,
            &scf,
            &solver,
            &propagator,
            &system,
            &static_leg,
            &dynamic_leg,
            &frozen,
            (omega, &sc, &sc_t, &scale),
            &signed_dynamic.odd,
        )
        .expect("static-dynamic pair");
        let mine = second_order_pair_response_at_frequency(
            &mut generated,
            &scf,
            &solver,
            &propagator,
            &system,
            &static_leg,
            &dynamic_leg,
            &frozen,
            Some(SignedPair {
                leg_a: &signed_static,
                leg_b: &signed_dynamic,
                sc: &sc,
                sc_t: &sc_t,
                scale: &scale,
            }),
        )
        .expect("signed pair");
        let diff = |a: &Matrix, b: &Matrix| -> f64 {
            let mut worst = 0.0_f64;
            for r in 0..a.nrows() {
                for c in 0..a.ncols() {
                    worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
                }
            }
            worst
        };
        let even_ref = reference
            .even
            .u_vo
            .to_ov_matrices(&system)
            .expect("vo")
            .remove(0);
        let even_mine = mine
            .even
            .u_vo
            .to_ov_matrices(&system)
            .expect("vo")
            .remove(0);
        let gaps = [
            (diff(&even_mine, &even_ref), even_ref.max_abs(), "Z^(ab)_vo"),
            (
                diff(&mine.even.p_ab, &reference.even.p_ab),
                reference.even.p_ab.max_abs(),
                "P^(ab)",
            ),
            (
                diff(&mine.odd_rotation, &reference.odd_rotation),
                reference.odd_rotation.max_abs(),
                "D^(ab)",
            ),
        ];
        for (gap, scale, what) in gaps {
            println!("static-dynamic cross-gate {what}: |gap| {gap:.3e} on scale {scale:.3e}");
            assert!(
                scale > 1.0e-6,
                "{what} is numerically zero; the gate is vacuous"
            );
            assert!(
                gap <= 1.0e-10 * scale,
                "{what}: the dynamic-dynamic path with a static leg is not the static-dynamic \
                 pair ({gap:.3e} on {scale:.3e})"
            );
        }
        assert_eq!(mine.omega, omega);
    }

    #[test]
    fn damping_requires_a_positive_finite_width() {
        for width in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                DynamicGammaOptions {
                    damping: Some(width),
                    ..Default::default()
                }
                .validate(),
                Err(GxtbError::InvalidInput(_))
            ));
        }
        DynamicGammaOptions {
            damping: Some(0.001),
            ..Default::default()
        }
        .validate()
        .unwrap();
    }

    /// GATE 5 (structural): at `w = 0` every OBJECT the frequency route
    /// builds is bit-identical to the one the static route builds.
    ///
    /// Gate 1 compares the finished tensors; this one compares the inputs, so
    /// that a future divergence is LOCALIZED instead of only detected. It is
    /// what turned "the static limit disagrees by 2.1e-1" into "the legs and
    /// the pairs agree bit for bit, so the difference is in the assembly" —
    /// which is how the missing `gamma = -E^(4)` sign was found.
    #[test]
    fn the_frequency_route_objects_are_bit_identical_to_the_static_ones_at_zero() {
        use crate::response::assembly_2np1::field_first_order_legs;
        use crate::response::second_order::second_order_field_responses_from_state;

        let molecule = water();
        let calculator = calculator();
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = false;
        let mut generated = calculator
            .generate_scf_state(&molecule, scf.clone())
            .expect("SCF");
        let solver = ResponseSolverConfig::default();

        // --- the STATIC route's legs -------------------------------------
        let finished = second_order_field_responses_from_state(&mut generated, &scf, &solver)
            .expect("field second order");
        let (propagator, _system) = restricted_system(&generated).expect("system");
        let static_legs = field_first_order_legs(&mut generated, &scf, &propagator, &finished)
            .expect("static legs");

        // --- MY legs at w = 0 ---------------------------------------------
        let density_total = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let field_operators =
            field_coupling_operators(&mut generated.scc_potential, &density_total).expect("h^F");
        let (propagator2, system2) = restricted_system(&generated).expect("system 2");
        let overlap = generated
            .electronic_state
            .overlap
            .as_ref()
            .expect("overlap")
            .clone();
        let sc = overlap.mul(&propagator2.orbital_coefficients).expect("SC");
        let sc_t = sc.transpose();
        let scale = frequency_shift_scale(&propagator2).expect("scale");

        for axis in 0..3 {
            let (leg, _) = field_leg_at_frequency(
                &mut generated,
                &scf,
                &propagator2,
                &system2,
                &sc,
                &sc_t,
                &scale,
                &field_operators,
                axis,
                0.0,
                &solver,
            )
            .expect("my leg");
            let reference = &static_legs[axis];
            let diff = |a: &Matrix, b: &Matrix| -> f64 {
                let mut worst = 0.0_f64;
                for r in 0..a.nrows() {
                    for c in 0..a.ncols() {
                        worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
                    }
                }
                worst
            };
            let worst = diff(&leg.density, &reference.density)
                .max(diff(&leg.rotation, &reference.rotation))
                .max(diff(&leg.fock_mo, &reference.fock_mo))
                .max(diff(&leg.multiplier_mo, &reference.multiplier_mo))
                .max(diff(&leg.overlap_mo, &reference.overlap_mo));
            println!(
                "axis {axis}: |dP| {:.3e} (scale {:.3e}), |dU| {:.3e}, |dF| {:.3e}, |deps| {:.3e}, \
                 |dS| {:.3e}",
                diff(&leg.density, &reference.density),
                reference.density.max_abs(),
                diff(&leg.rotation, &reference.rotation),
                diff(&leg.fock_mo, &reference.fock_mo),
                diff(&leg.multiplier_mo, &reference.multiplier_mo),
                diff(&leg.overlap_mo, &reference.overlap_mo),
            );
            assert_eq!(
                worst, 0.0,
                "leg {axis} of the frequency route at w = 0 is not the static leg"
            );
            assert!(
                reference.density.max_abs() > 1.0e-6,
                "leg {axis} is numerically zero, so comparing it proves nothing"
            );
        }
        // Also: do the two propagators agree?
        let mut worst_c = 0.0_f64;
        for r in 0..propagator.orbital_coefficients.nrows() {
            for c in 0..propagator.orbital_coefficients.ncols() {
                worst_c = worst_c.max(
                    (propagator.orbital_coefficients[(r, c)]
                        - propagator2.orbital_coefficients[(r, c)])
                        .abs(),
                );
            }
        }
        println!("propagator coefficient difference {worst_c:.3e}");
        assert_eq!(
            worst_c, 0.0,
            "the two routes diagonalize to different orbitals"
        );
        let mut worst_h = 0.0_f64;
        for axis in 0..3 {
            for r in 0..field_operators[axis].nrows() {
                for c in 0..field_operators[axis].ncols() {
                    worst_h = worst_h.max(
                        (field_operators[axis][(r, c)] - finished.field_operators[axis][(r, c)])
                            .abs(),
                    );
                }
            }
        }
        println!("field operator difference {worst_h:.3e}");
        assert_eq!(worst_h, 0.0, "the two routes use different field operators");

        // --- the PAIR objects, both routes, for the (x, x) pair ----------
        let diff = |a: &Matrix, b: &Matrix| -> f64 {
            let mut worst = 0.0_f64;
            for r in 0..a.nrows() {
                for c in 0..a.ncols() {
                    worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
                }
            }
            worst
        };
        for (alpha, beta) in [(0usize, 0usize), (0, 1), (1, 2)] {
            let reference_response = finished
                .pairs
                .iter()
                .find(|pair| pair.axes == (alpha, beta))
                .expect("static pair");
            let frozen_pair = frozen_pair_objects(
                None,
                static_legs[alpha].id,
                static_legs[beta].id,
                &static_legs[alpha].density,
                &static_legs[beta].density,
            )
            .expect("frozen pair");
            let mine = second_order_pair_response_at_frequency(
                &mut generated,
                &scf,
                &solver,
                &propagator2,
                &system2,
                &static_legs[alpha],
                &static_legs[beta],
                &frozen_pair,
                None,
            )
            .expect("my pair")
            .even;
            let worst = diff(&mine.p_ab, &reference_response.response.p_ab).max(diff(
                &mine.fock_ab_bilinear_ao,
                &reference_response.response.fock_ab_bilinear_ao,
            ));
            println!(
                "pair ({alpha},{beta}): |dP_ab| {:.3e} (scale {:.3e}), |dg| {:.3e}",
                diff(&mine.p_ab, &reference_response.response.p_ab),
                reference_response.response.p_ab.max_abs(),
                diff(
                    &mine.fock_ab_bilinear_ao,
                    &reference_response.response.fock_ab_bilinear_ao
                ),
            );
            assert_eq!(
                worst, 0.0,
                "the ({alpha},{beta}) pair of the frequency route at w = 0 is not the static pair"
            );
        }

        // --- is `g` symmetric? the static table is NOT sorted -------------
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        let g01 = restricted_g_bilinear(
            state,
            potential,
            &scf,
            &static_legs[0].density,
            &static_legs[1].density,
        )
        .expect("g01");
        let g10 = restricted_g_bilinear(
            state,
            potential,
            &scf,
            &static_legs[1].density,
            &static_legs[0].density,
        )
        .expect("g10");
        // MEASURED, because the static route indexes its `g` table WITHOUT
        // sorting the pair while this module's cache sorts it: if `g` were
        // asymmetric at a resolvable level the two would differ. On the field
        // legs `g` is numerically zero, so the question does not arise here —
        // recorded rather than assumed, since a nuclear tuple would not be
        // able to say the same.
        println!(
            "g asymmetry |g(0,1) - g(1,0)| = {:.3e} on scale {:.3e}",
            diff(&g01, &g10),
            g01.max_abs()
        );
        assert!(
            diff(&g01, &g10) <= 1.0e-14 * g01.max_abs().max(1.0),
            "g is asymmetric at a resolvable level, so sorting its cache key changes numbers"
        );
    }
}
