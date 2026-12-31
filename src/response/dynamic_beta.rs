// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The FREQUENCY-DEPENDENT first hyperpolarizability
//! `beta(-omega_sigma; omega_1, omega_2)` — second-harmonic generation, the
//! electro-optic Pockels effect, optical rectification, sum- and
//! difference-frequency generation and the static tensor as ONE object at one
//! set of arguments (theory §24 one order down, design §13 row `beta`).
//!
//! # One object, six names
//!
//! Exactly as `crate::response::dynamic_hyperpolarizability` treats THG, the
//! optical Kerr effect, dc-Kerr and the static `gamma` as one object at four
//! sets of arguments, the second-order processes are one object at six:
//!
//! ```text
//!   SHG   beta(-2w; w, w)        second-harmonic generation
//!   EOPE  beta(-w; w, 0)         the electro-optic (Pockels) effect
//!   OR    beta(0; w, -w)         optical rectification
//!   SFG   beta(-(w1+w2); w1, w2) sum-frequency generation
//!   DFG   beta(-(w1-w2); w1, -w2) difference-frequency generation
//!   static beta(0; 0, 0)
//! ```
//!
//! [`BetaFrequencies::label`] prints the standard notation with the numbers
//! substituted and [`BetaFrequencies::process`] names the process, so a tensor
//! at finite frequency never travels without its argument list.
//!
//! # What changes against the static assembly, and what does not
//!
//! Nothing in the `2n+1` term table of theory §4 changes: it is the
//! quasi-energy derivative verbatim (theory §24.10.1). Every frozen operator
//! and every kernel is a derivative of the TIME-INDEPENDENT energy functional
//! and does not know about a frequency. The frequency enters ONLY through
//! which first-order response is substituted in which slot:
//!
//! ```text
//!   legs      a = (alpha, -omega_sigma), b = (beta, w1), c = (gamma, w2)
//!   first order  Z^x at w_x^2 (one solve per |w| group),
//!                D^x = w_x Delta^-1 Z^x with the slot's SIGN (closed form)
//! ```
//!
//! with the SUM RULE `omega_sigma = w1 + w2`, so the three leg frequencies sum
//! to zero. `beta` is a `2n+1` quantity: it needs FIRST-ORDER responses only
//! and solves NO second-order pair.
//!
//! # The signed legs (signed dynamic-response legs), and what the electro-optic oracle said
//!
//! Every kernel argument of a leg — its density, its first-order Fock, its
//! multiplier — is the CONTRACTED `Z = (X + Y)/2`, identical at `+w` and
//! `-w`. Every bilinear ROTATION product of the table is not: under the
//! ket/bra substitution of theory (24.16) the `Tr(F^i P^{(jk)}_UU)` term and
//! the constraint trace of slot `i` take the kets `X = Z + D` and bras
//! `Y = Z - D` of the other two legs, which adds
//! `-Tr(F^i (D_j f D_kᵀ + D_k f D_jᵀ)) + Tr(f eps^i (D_jᵀD_k + D_kᵀD_j))`
//! per slot (theory (24.19)) and nothing else. The electro-optic oracle
//! (GATE B3: `beta(-w; w, 0)` against the FIRST static-field difference of
//! the analytic `alpha(w)`) was built to say whether the `O(w^2)` defect of
//! theory §24.9 lived in the leg or in the second-order pair machinery,
//! which `beta` does not have. Its verdict is recorded on
//! `the_electro_optic_oracle_closes_at_every_frequency`: the defect reached
//! this `2n+1` route through the legs' rotation factors — so the leg
//! representation was convicted — while the pair machinery was neither
//! convicted nor exonerated by it (there is none here); theory §24.10.4
//! shows the `gamma` pairs needed their own odd sector as well.
//!
//! # The open shell (open-shell dynamic response, theory §24.11)
//!
//! An UNRESTRICTED converged state takes the per-spin engine of
//! `response::dynamic_open_shell`: each `|w|` group's three legs are coupled
//! two-spin paired solves completed by the static open-shell leg builder,
//! each slot's odd half is `D^s = w (Delta^s)^-1 Z^s` per channel, and the
//! `2n+1` is `third_derivative` per spin block with (24.19) per spin. The
//! static arguments reproduce the open-shell static `beta` bit for bit, and a
//! `force_unrestricted` singlet the restricted tensor.
//!
//! # Kleinman symmetry at finite frequency is DISPERSION, not error
//!
//! The static `beta` is symmetric under all 6 index permutations. At finite
//! frequency it is symmetric only under permutations of the (index, frequency)
//! PAIRS, so permuting indices alone relates DIFFERENT components.
//! [`DynamicFirstHyperpolarizability::kleinman_dispersion`] is therefore
//! reported as a dispersion measure that vanishes as `w -> 0`;
//! [`DynamicFirstHyperpolarizability::intrinsic_asymmetry`] is the residual of
//! the INPUT-leg swap that IS a symmetry at these arguments (a gate), and
//! [`DynamicFirstHyperpolarizability::overall_permutation_residual`] the
//! lossless overall one the assembly does not impose (a measurement).

#[path = "damped_nonlinear.rs"]
pub(crate) mod damped;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::assembly_2np1::{
    AssemblyOptions, SolveStatus, ThirdOrderFrozen, restricted_system, third_derivative,
};
use crate::response::dynamic_hyperpolarizability::{
    field_leg_at_frequency_with, odd_odd_trace,
};
use crate::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, frequency_shift_scale, rpa_field_spectrum,
};
use crate::response::hyperpolarizability::analytic_beta_applies;
use crate::response::perturbation::Provenance;
use crate::response::polarizability::field_coupling_operators;
use crate::response::second_order::{FirstOrderLeg, SignedFirstOrder};
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::restricted_g_bilinear;

/// `beta(-omega_sigma; omega_1, omega_2)` in the standard notation: the two
/// INPUT frequencies, with the output fixed by the sum rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaFrequencies {
    /// `(omega_1, omega_2)` in Hartree.
    pub input: [f64; 2],
}

impl BetaFrequencies {
    /// Second-harmonic generation `beta(-2w; w, w)`.
    #[must_use]
    pub fn second_harmonic(omega: f64) -> Self {
        Self {
            input: [omega, omega],
        }
    }

    /// The electro-optic (Pockels) effect `beta(-w; w, 0)` — the one set of
    /// arguments with an INDEPENDENT oracle, because its static leg makes it
    /// the first field-derivative of `alpha(w)` (module docs, GATE B3).
    #[must_use]
    pub fn electro_optic(omega: f64) -> Self {
        Self {
            input: [omega, 0.0],
        }
    }

    /// Optical rectification `beta(0; w, -w)`.
    #[must_use]
    pub fn optical_rectification(omega: f64) -> Self {
        Self {
            input: [omega, -omega],
        }
    }

    /// Sum-frequency generation `beta(-(w1 + w2); w1, w2)`.
    #[must_use]
    pub fn sum_frequency(omega_1: f64, omega_2: f64) -> Self {
        Self {
            input: [omega_1, omega_2],
        }
    }

    /// Difference-frequency generation `beta(-(w1 - w2); w1, -w2)`. Both
    /// arguments are given as POSITIVE frequencies and the second is negated
    /// here, which is what makes `difference_frequency(w, w)` optical
    /// rectification rather than a sign mistake.
    #[must_use]
    pub fn difference_frequency(omega_1: f64, omega_2: f64) -> Self {
        Self {
            input: [omega_1, -omega_2],
        }
    }

    /// All three legs static — the arguments that must reproduce
    /// `response::hyperpolarizability` bit for bit.
    #[must_use]
    pub fn static_limit() -> Self {
        Self { input: [0.0; 2] }
    }

    /// `omega_sigma = omega_1 + omega_2`.
    #[must_use]
    pub fn omega_sigma(&self) -> f64 {
        self.input[0] + self.input[1]
    }

    /// The three LEG frequencies `(-omega_sigma, w1, w2)`, which sum to zero
    /// by construction.
    #[must_use]
    pub fn leg_frequencies(&self) -> [f64; 3] {
        [-self.omega_sigma(), self.input[0], self.input[1]]
    }

    /// Every leg frequency is zero.
    #[must_use]
    pub fn is_static(&self) -> bool {
        self.leg_frequencies().iter().all(|w| *w == 0.0)
    }

    /// Every frequency an OBJECT of this assembly is solved at: the three
    /// legs, as absolute values (the paired equation is even in `w`). There
    /// are no second-order objects — that is the point of a `2n+1` assembly.
    #[must_use]
    pub fn object_frequencies(&self) -> Vec<(String, f64)> {
        self.leg_frequencies()
            .iter()
            .enumerate()
            .map(|(slot, w)| (format!("first-order leg {slot}"), w.abs()))
            .collect()
    }

    /// [`Self::object_frequencies`] as one readable line, for a message.
    #[must_use]
    pub fn object_frequency_line(&self) -> String {
        self.object_frequencies()
            .iter()
            .map(|(what, w)| format!("{what} at |w| = {w:.6}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The conventional label, e.g. `beta(-0.060000; 0.030000, 0.030000)`.
    #[must_use]
    pub fn label(&self) -> String {
        format!(
            "beta(-{:.6}; {:.6}, {:.6})",
            self.omega_sigma(),
            self.input[0],
            self.input[1]
        )
    }

    /// The PROCESS these arguments name, classified from the arguments
    /// themselves rather than from which constructor was used — so a tensor
    /// reached through [`Self::sum_frequency`] with two equal frequencies is
    /// reported as second-harmonic generation, which is what it is.
    #[must_use]
    pub fn process(&self) -> &'static str {
        let [w1, w2] = self.input;
        if w1 == 0.0 && w2 == 0.0 {
            return "static";
        }
        if w1 == w2 {
            return "second-harmonic generation (SHG)";
        }
        if w1 == -w2 {
            return "optical rectification (OR)";
        }
        if w1 == 0.0 || w2 == 0.0 {
            return "electro-optic Pockels effect (EOPE)";
        }
        if w1.signum() == w2.signum() {
            "sum-frequency generation (SFG)"
        } else {
            "difference-frequency generation (DFG)"
        }
    }

    /// The process and its argument list in one string — what every surface
    /// prints beside the tensor.
    #[must_use]
    pub fn process_label(&self) -> String {
        format!("{}: {}", self.process(), self.label())
    }

    /// ASSERT the sum rule (theory §24.3 one order down). It holds by
    /// construction of [`Self::leg_frequencies`], and is checked anyway: it is
    /// the invariant the slot-to-frequency map stands on, and an assertion
    /// that can only fail if that map is changed is exactly the assertion
    /// worth having.
    ///
    /// # Errors
    /// A non-finite frequency, or a broken sum rule.
    pub fn validate(&self) -> Result<()> {
        for (index, w) in self.input.iter().enumerate() {
            if !w.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "dynamic beta: omega_{} is {w}, which is not a frequency",
                    index + 1
                )));
            }
        }
        let legs = self.leg_frequencies();
        if !legs[0].is_finite() {
            return Err(GxtbError::InvalidInput(
                "dynamic beta: the output (sum) frequency is outside the finite range".into(),
            ));
        }
        let sum: f64 = legs.iter().sum();
        let scale = legs.iter().fold(1.0_f64, |acc, w| acc.max(w.abs()));
        if !sum.is_finite() || sum.abs() > 1.0e-12 * scale {
            return Err(GxtbError::InvalidInput(format!(
                "dynamic beta: the three leg frequencies {legs:?} must sum to zero (the sum \
                 rule omega_sigma = omega_1 + omega_2), and they sum to {sum:.3e}"
            )));
        }
        Ok(())
    }
}

/// Controls of [`dynamic_first_hyperpolarizability`].
#[derive(Clone, Debug)]
pub struct DynamicBetaOptions {
    /// Response-solver controls, shared by every solve.
    pub solver: ResponseSolverConfig,
    /// `2n+1` assembly policy (design §2.2 `allow_unconverged`).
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
    /// (`DynamicPolarizabilityOptions::time_odd_exchange`): the legs solve
    /// with `(A−B) = Δ + K⁻`, their odd halves are `D = ω (A−B)⁻¹ Z`, and
    /// the `2n+1` table gains the odd-sector terms of
    /// `response::time_odd_exchange::beta_correction`. `false` (the default)
    /// keeps the real-symmetric extension `E(Sym P)`.
    pub time_odd_exchange: bool,
}

impl DynamicBetaOptions {
    /// Every check that needs only the OPTIONS, so it can run before the SCF.
    ///
    /// # Errors
    /// A solver control out of range, a non-positive or non-finite
    /// `near_resonance_window`, or an invalid damping width.
    pub fn validate(&self) -> Result<()> {
        self.solver.validate()?;
        if !(self.near_resonance_window > 0.0) || !self.near_resonance_window.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "dynamic beta: near_resonance_window must be positive and finite, got {}",
                self.near_resonance_window
            )));
        }
        validate_damping(self.damping)
    }
}

impl Default for DynamicBetaOptions {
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

/// Validate the optical damping width before running an SCF.
pub(crate) fn validate_damping(damping: Option<f64>) -> Result<()> {
    if let Some(width) = damping {
        if !width.is_finite() || width <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "The optical damping width must be positive and finite, got {width} Eh"
            )));
        }
    }
    Ok(())
}

/// `beta` at one set of arguments.
#[derive(Clone, Debug)]
pub struct DynamicFirstHyperpolarizability {
    /// `tensor[alpha][beta][gamma]` (a.u.), the index order of
    /// `beta(-omega_sigma; omega_1, omega_2)`.
    pub tensor: [[[f64; 3]; 3]; 3],
    /// Absorptive tensor in atomic units for a requested positive linewidth.
    pub tensor_imaginary: Option<[[[f64; 3]; 3]; 3]>,
    /// Adiabatic width in Hartree per incident field.
    pub damping: Option<f64>,
    /// The arguments, so a result can always say what it is.
    pub frequencies: BetaFrequencies,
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
    /// Response solves actually spent — `3 * (distinct |w| groups)`.
    pub solve_count: usize,
    /// The residual of the FULL 6-permutation (Kleinman) symmetry. At finite
    /// frequency this is a DISPERSION measure and NOT an error; it vanishes as
    /// the arguments go static.
    pub kleinman_dispersion: f64,
    /// The residual of the INPUT-leg swap (slots 1, 2) when the two carry the
    /// same frequency — permuted WITH their frequencies. The two legs are then
    /// literally the same cached objects, so the assembly imposes this
    /// structurally and it is a GATE.
    pub intrinsic_asymmetry: f64,
    /// How many entries [`Self::intrinsic_asymmetry`] was taken over. ZERO
    /// means the symmetry does not EXIST at these arguments (`w1 != w2`), and
    /// the residual beside it is vacuous rather than passing.
    pub intrinsic_comparisons: usize,
    /// The residual of the swaps that exchange an input leg with the OUTPUT
    /// leg at the same frequency — the LOSSLESS overall permutation symmetry.
    /// Just as true of the exact undamped response, but NOT imposed by the
    /// `2n+1` assembly (slot 0 is the contracted slot and the other two are
    /// inside the kernel), so it is a MEASUREMENT rather than a gate.
    pub overall_permutation_residual: f64,
    /// How many entries [`Self::overall_permutation_residual`] was taken
    /// over. ZERO at every standard second-order process — an output-leg swap
    /// needs `-omega_sigma` to equal one of the inputs, which SHG `(-2w; w,
    /// w)`, EOPE `(-w; w, 0)` and optical rectification `(0; w, -w)` never do
    /// — so unlike `gamma`'s optical-Kerr arguments, `beta` has no INTERNAL
    /// check of the frequency bookkeeping and the external oracle is the only
    /// one there is.
    pub overall_comparisons: usize,
    /// Solver and model warnings, verbatim. The first line of a
    /// finite-frequency result always names the process and its arguments.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] when every solve converged.
    pub provenance: Provenance,
}

impl DynamicFirstHyperpolarizability {
    /// `|beta|` over all 27 components.
    #[must_use]
    pub fn max_abs(&self) -> f64 {
        let real = self.tensor.iter().flatten().flatten();
        if let Some(imaginary) = &self.tensor_imaginary {
            real.zip(imaginary.iter().flatten().flatten())
                .map(|(r, i)| r.hypot(*i))
                .fold(0.0, f64::max)
        } else {
            real.map(|v| v.abs()).fold(0.0, f64::max)
        }
    }

    /// `beta_z = (1/3) sum_a (beta_zaa + beta_aza + beta_aaz)`, the
    /// Cartesian molecular vector in the same normalization as the static
    /// response.
    #[must_use]
    pub fn vector_z(&self) -> f64 {
        super::hyperpolarizability::molecular_beta_vector_z(&self.tensor)
    }

    /// Absorptive part of the same tensor contraction, when damping is requested.
    #[must_use]
    pub fn vector_z_imaginary(&self) -> Option<f64> {
        self.tensor_imaginary
            .as_ref()
            .map(super::hyperpolarizability::molecular_beta_vector_z)
    }
}

/// Which `|w|` group each slot belongs to, and each slot's SIGNED frequency
/// (the solve is even in `w`, the odd half of the leg is not).
pub(crate) struct BetaFrequencyPlan {
    /// Distinct `|leg frequency|` values, in first-appearance order.
    pub(crate) groups: Vec<f64>,
    /// Group index of each of the three slots.
    pub(crate) slot_group: [usize; 3],
    /// The signed leg frequency of each slot, `-0.0` folded onto `+0.0`.
    pub(crate) slot_frequency: [f64; 3],
}

impl BetaFrequencyPlan {
    pub(crate) fn new(frequencies: &BetaFrequencies) -> Self {
        let legs = frequencies.leg_frequencies();
        let mut groups: Vec<f64> = Vec::new();
        let mut slot_group = [0usize; 3];
        let mut slot_frequency = [0.0_f64; 3];
        for (slot, w) in legs.iter().enumerate() {
            slot_frequency[slot] = w + 0.0;
            let magnitude = w.abs();
            let found = groups.iter().position(|&frequency| frequency == magnitude);
            slot_group[slot] = match found {
                Some(index) => index,
                None => {
                    groups.push(magnitude);
                    groups.len() - 1
                }
            };
        }
        Self {
            groups,
            slot_group,
            slot_frequency,
        }
    }
}

/// `beta(-omega_sigma; omega_1, omega_2)` for a closed-shell molecule or a
/// collinear open shell (module docs; the open shell per spin, theory §24.11,
/// open-shell dynamic response).
///
/// A positive damping width uses complex density derivatives with one
/// partial-pivoted factorization per distinct signed complex sum frequency.
///
/// # Undamped cost
///
/// `3 * (number of distinct |leg frequency| groups)` first-order solves and
/// NOTHING else — there is no second-order pair in a `2n+1` assembly. The
/// static arguments spend the same THREE solves `response::hyperpolarizability`
/// spends, which is what makes the static limit an identity rather than a
/// coincidence; SHG, EOPE and OR spend six; SFG and DFG at two independent
/// frequencies spend nine. An open shell spends the same counts, each solve
/// one coupled two-spin CG.
///
/// # Errors
///
/// Everything [`analytic_beta_applies`] refuses (a periodic cell, periodic third-order response),
/// non-finite frequencies, broken frequency sum rules, invalid damping widths,
/// and undamped requests at or beyond the near-resonant boundary.
pub fn dynamic_first_hyperpolarizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    frequencies: &BetaFrequencies,
    options: &DynamicBetaOptions,
) -> Result<DynamicFirstHyperpolarizability> {
    frequencies.validate()?;
    // Ahead of the SCF: an inadmissible request must cost nothing.
    options.validate()?;
    analytic_beta_applies(molecule, scf_options)?;
    let scf_options = &crate::nn::path::fitted(scf_options, molecule)?;
    let mut generated = calculator.generate_scf_state(molecule, scf_options.clone())?;
    dynamic_beta_from_state(&mut generated, scf_options, frequencies, options)
}

/// [`dynamic_first_hyperpolarizability`] on an already-converged state.
///
/// Carries every guard of [`dynamic_first_hyperpolarizability`]: the
/// arguments, the solver controls, the damping width and the periodic
/// refusal (asked from the state's own molecule, so the two entry points
/// cannot drift — the `gamma` module records what happened the one time they
/// did). An UNRESTRICTED state is routed to the per-spin engine
/// (`response::dynamic_open_shell`, theory §24.11); until open-shell dynamic response it
/// was refused here by name.
///
/// # Errors
/// As [`dynamic_first_hyperpolarizability`], minus only the SCF itself.
pub fn dynamic_beta_from_state(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    frequencies: &BetaFrequencies,
    options: &DynamicBetaOptions,
) -> Result<DynamicFirstHyperpolarizability> {
    frequencies.validate()?;
    options.validate()?;
    super::hyperpolarizability::require_fixed_basis_for_nonlinear_response(
        super::polarizability::has_iterated_basis(generated, options_scf),
        "first hyperpolarizability",
        "second",
    )?;
    let post = crate::solvation::cpcmx_post::requested(options_scf);
    if options.time_odd_exchange {
        super::time_odd_exchange::refuse_unsupported(
            generated,
            "the frequency-dependent first hyperpolarizability",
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
        let mut result = dynamic_beta_from_state(generated, &conductor, frequencies, options)?;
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
            result.tensor[index / 9][index / 3 % 3][index % 3] += value.re;
            if let Some(imaginary) = result.tensor_imaginary.as_mut() {
                imaginary[index / 9][index / 3 % 3][index % 3] += value.im;
            }
        }
        let values: Vec<faer::c64> = (0..correction.values.len())
            .map(|index| {
                faer::c64::new(
                    result.tensor[index / 9][index / 3 % 3][index % 3],
                    result
                        .tensor_imaginary
                        .map_or(0.0, |imaginary| imaginary[index / 9][index / 3 % 3][index % 3]),
                )
            })
            .collect();
        let symmetry = damped::symmetry(&values, &frequencies.leg_frequencies());
        result.kleinman_dispersion = symmetry.dispersion;
        result.intrinsic_asymmetry = symmetry.intrinsic;
        result.overall_permutation_residual = symmetry.overall;
        result.intrinsic_comparisons = symmetry.intrinsic_count;
        result.overall_comparisons = symmetry.overall_count;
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
        use crate::response::hyperpolarizability::{
            BetaOptions, static_post_scf_beta_from_state, static_thermal_beta_from_state,
        };
        analytic_beta_applies(&generated.scc_potential.molecule, options_scf)?;
        let static_options = BetaOptions {
            solver: options.solver,
            assembly: options.assembly,
        };
        let beta = if post {
            static_post_scf_beta_from_state(generated, options_scf, &static_options)?
        } else {
            static_thermal_beta_from_state(generated, options_scf, &static_options)?
        };
        let (
            intrinsic_asymmetry,
            intrinsic_comparisons,
            overall_permutation_residual,
            overall_comparisons,
        ) = permutation_residuals(&beta.tensor, frequencies);
        return Ok(DynamicFirstHyperpolarizability {
            tensor: beta.tensor,
            tensor_imaginary: None,
            damping: None,
            frequencies: *frequencies,
            omega_sigma: frequencies.omega_sigma(),
            lowest_excitation: None,
            resonance_margin: None,
            converged: beta.converged,
            max_cg_residual: beta.max_cg_residual,
            solve_count: beta.solve_count,
            kleinman_dispersion: full_permutation_residual(&beta.tensor),
            intrinsic_asymmetry,
            intrinsic_comparisons,
            overall_permutation_residual,
            overall_comparisons,
            warnings: beta.warnings,
            provenance: beta.provenance,
        });
    }
    analytic_beta_applies(&generated.scc_potential.molecule, options_scf)?;
    let thermal = damped::is_thermal(generated);
    // An ALLOW-LIST of reference classes, read off the
    // CONVERGED state and never off the multiplicity: the restricted class
    // takes the closed-shell assembly, the collinear unrestricted class (a
    // doublet, a triplet, a `force_unrestricted` singlet) the per-spin engine
    // since open-shell dynamic response (theory §24.11), and a class added later is
    // refused by its label before any solve.
    let class = generated.reference_class();
    let open_shell = if class.is_restricted() {
        false
    } else if class.is_unrestricted() {
        true
    } else {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the frequency-dependent first hyperpolarizability of the {} reference (the \
                 per-spin engine serves the restricted and the collinear unrestricted classes)",
                class.label()
            ),
            stage: "open-shell dynamic response (theory §24.11)".to_string(),
        });
    };
    let plan = BetaFrequencyPlan::new(frequencies);
    let mut warnings: Vec<String> = Vec::new();

    // ---- the resonance test, BEFORE any solve -----------------------------
    let (lowest_excitation, resonance_margin) = if frequencies.is_static() {
        (None, None)
    } else {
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
            super::time_odd_exchange::lowest_excitation_of_state(generated, options_scf, &dynamic)?
        } else {
            let spectrum = rpa_field_spectrum(generated, options_scf, 1, &dynamic)?;
            *spectrum.omegas.first().ok_or_else(|| {
                GxtbError::InvalidInput("dynamic beta: the RPA spectrum returned no root".into())
            })?
        };
        let mut margin = f64::INFINITY;
        for (what, w) in frequencies.object_frequencies() {
            if w == 0.0 {
                continue;
            }
            let distance = (omega_1 - w).abs();
            margin = margin.min(distance);
            if options.damping.is_none()
                && (w >= omega_1 || omega_1 - w < options.near_resonance_window)
            {
                let why = if w >= omega_1 {
                    format!(
                        "AT or ABOVE the lowest RPA excitation w_I = {omega_1:.6} Eh (past it by \
                         {distance:.3e})"
                    )
                } else {
                    format!(
                        "inside the near-resonant window of the lowest RPA excitation w_I = \
                         {omega_1:.6} Eh (|w - w_I| = {distance:.3e} < {:.3e})",
                        options.near_resonance_window
                    )
                };
                return Err(GxtbError::InvalidInput(format!(
                    "dynamic beta {} [{}]: the {what} is solved at |w| = {w:.6} Eh, which is \
                     {why}. The paired operator is indefinite there, the undamped response has \
                     no absorptive part, and this formulation is not the physical answer — \
                     refusing rather than returning a large number. These arguments solve {}, \
                     so the resonance conditions are at those fractions of every excitation",
                    frequencies.label(),
                    frequencies.process(),
                    frequencies.object_frequency_line()
                )));
            }
        }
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
        let mut tensor = [[[0.0; 3]; 3]; 3];
        let mut imaginary = [[[0.0; 3]; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let value = response.values[3 * (3 * (a) + b) + c];
                    tensor[a][b][c] = value.re;
                    imaginary[a][b][c] = value.im;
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
        return Ok(DynamicFirstHyperpolarizability {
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
            intrinsic_comparisons: sym.intrinsic_count,
            overall_comparisons: sym.overall_count,
            warnings,
            provenance: response.status.provenance(),
        });
    }
    // ---- the tensor: the closed-shell assembly, or the per-spin one -------
    let (tensor, solve_count, converged, max_residual) = if open_shell {
        let outcome = crate::response::dynamic_open_shell::beta_tensor_open_shell(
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
        restricted_beta_tensor(generated, options_scf, options, &plan, &mut warnings)?
    };
    let status = SolveStatus {
        converged,
        max_residual,
        iterations: 0,
    };

    let kleinman_dispersion = full_permutation_residual(&tensor);
    let (
        intrinsic_asymmetry,
        intrinsic_comparisons,
        overall_permutation_residual,
        overall_comparisons,
    ) = permutation_residuals(&tensor, frequencies);
    // The process and its argument list, ALWAYS — a tensor at finite frequency
    // is meaningless without them, and a caller who gets one without the
    // arguments would reasonably read it as the static tensor.
    warnings.push(format!(
        "MODEL [beta(w)] {} with omega_sigma = {:.6} Eh, the sum of the inputs by \
         construction. The objects solved are {} — three FIRST-ORDER legs and no \
         second-order pair (2n+1), each leg entering through its SIGNED response U(+-w) = Z \
         +- w Delta^-1 Z (theory 24.10). Kleinman symmetry is NOT expected at finite frequency and \
         its residual {:.3e} is reported as DISPERSION. The INPUT-leg permutation residual is \
         {:.3e} over {} compared entries (a GATE: the two legs are the same cached objects \
         when their frequencies agree); the OUTPUT-leg (lossless overall permutation) residual \
         is {:.3e} over {} compared entries, MEASURED and not gated. A count of ZERO means the \
         symmetry does not EXIST at these arguments and the residual beside it says nothing: \
         an output-leg swap needs -omega_sigma to equal an input, which SHG, EOPE and optical \
         rectification never do",
        frequencies.process_label(),
        frequencies.omega_sigma(),
        frequencies.object_frequency_line(),
        kleinman_dispersion,
        intrinsic_asymmetry,
        intrinsic_comparisons,
        overall_permutation_residual,
        overall_comparisons
    ));
    if open_shell {
        warnings.push(
            "MODEL [beta(w), open shell] collinear unrestricted reference (theory 24.11): every \
             leg is ONE coupled two-spin solve (the UCPHF kernel couples the channels through \
             the even halves only), each channel's odd half is closed form, D^s = w \
             (Delta^s)^-1 Z^s, and the odd correction (24.19) is summed over the two channels"
                .to_string(),
        );
    }

    Ok(DynamicFirstHyperpolarizability {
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
        intrinsic_comparisons,
        overall_permutation_residual,
        overall_comparisons,
        warnings,
        provenance: status.provenance(),
    })
}

/// The CLOSED-SHELL tensor of [`dynamic_beta_from_state`] — its body until
/// open-shell dynamic response, moved here verbatim so the open-shell engine
/// (`response::dynamic_open_shell`) sits beside it rather than inside it.
/// Returns `(tensor, solve_count, converged, max_residual)`; the solver
/// warnings are appended to `warnings`.
fn restricted_beta_tensor(
    generated: &mut GeneratedScfState,
    options_scf: &GeneratedScfOptions,
    options: &DynamicBetaOptions,
    plan: &BetaFrequencyPlan,
    warnings: &mut Vec<String>,
) -> Result<([[[f64; 3]; 3]; 3], usize, bool, f64)> {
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
        Some(super::time_odd_exchange::TimeOddExchange::restricted(
            generated,
            &propagator,
        )?)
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

    // ---- the 2n+1 assembly, slot by slot -----------------------------------
    //
    // Term for term the static route's body (`hyperpolarizability::
    // restricted_beta_tensor`): the same `ThirdOrderFrozen::field_triple`, the
    // same hoisted `g[P^b, P^c]` (9 builds, not 27), the same `beta = -E^(3)`.
    // The ONLY difference is which leg each slot picks up.
    let status = SolveStatus {
        converged,
        max_residual,
        iterations: 0,
    };
    status.check("dynamic beta (first-order legs)", &options.assembly)?;
    let frozen = ThirdOrderFrozen::field_triple()?;
    let [group_a, group_b, group_c] = plan.slot_group;
    // The signed legs (theory §24.10.3): the SOLVE above is shared by a |w|
    // group, the odd half D = w Delta^-1 Z carries each slot's sign.
    let signed: Vec<Vec<SignedFirstOrder>> = (0..3)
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
                            odd: odd.odd_half(omega, std::slice::from_ref(rotation))?.remove(0),
                        }),
                    }
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    // The odd-sector objects of every slot leg (time-odd exchange only).
    let odd_legs: Option<Vec<Vec<super::time_odd_exchange::OddLeg>>> = match &odd {
        None => None,
        Some(odd) => Some(
            (0..3)
                .map(|slot| {
                    (0..3)
                        .map(|axis| {
                            odd.leg(0, &signed[slot][axis].even, &signed[slot][axis].odd)
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?,
        ),
    };
    let charge_response: Option<Vec<Vec<Vec<f64>>>> = match &odd {
        None => None,
        Some(odd) => Some(
            (0..3)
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
        ),
    };
    let mut tensor = [[[0.0f64; 3]; 3]; 3];
    for b in 0..3 {
        for c in 0..3 {
            let leg_b = &legs[group_b][b];
            let leg_c = &legs[group_c][c];
            let g_bc = restricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                options_scf,
                &leg_b.density,
                &leg_c.density,
            )?;
            let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
                debug_assert!(
                    std::ptr::eq(x, &leg_b.density) && std::ptr::eq(y, &leg_c.density),
                    "the 2n+1 assembly changed which densities it contracts through g[.,.]; \
                     the hoisted bilinear above is no longer the right one"
                );
                Ok(g_bc.clone())
            };
            for a in 0..3 {
                let slot_legs = [&legs[group_a][a], leg_b, leg_c];
                let mut e3 = third_derivative(
                    &propagator,
                    slot_legs,
                    &frozen,
                    &mut g,
                    status,
                    &options.assembly,
                )?;
                // The ket/bra substitution beyond the even legs (theory
                // (24.19)): each Tr(F^i P^{(jk)}_UU) and each constraint trace
                // of slot i adds its D_j D_k term. SKIPPED, not added as a
                // zero, when either odd half is an exact zero.
                let axes = [a, b, c];
                for i in 0..3 {
                    let (j, k) = ThirdOrderFrozen::complement(i);
                    let (signed_j, signed_k) = (&signed[j][axes[j]], &signed[k][axes[k]]);
                    if signed_j.is_static() || signed_k.is_static() {
                        continue;
                    }
                    e3 += odd_odd_trace(
                        &propagator,
                        &slot_legs[i].fock_mo,
                        &slot_legs[i].multiplier_mo,
                        &signed_j.odd,
                        &signed_k.odd,
                    )?;
                }
                // The time-odd exchange: the antisymmetric halves the
                // symmetric Fock does not see, and the charge dependence of
                // the odd energy.
                if let (Some(odd), Some(odd_legs), Some(charges)) =
                    (&odd, &odd_legs, &charge_response)
                {
                    let slot_odd = [&odd_legs[0][a], &odd_legs[1][b], &odd_legs[2][c]];
                    let potential = &generated.scc_potential;
                    let base = &generated.shell_charges;
                    let mut derivative = |slot: usize, density: &Matrix| -> Result<Matrix> {
                        odd.kernel_charge_derivative(
                            potential,
                            base,
                            &charges[slot][axes[slot]],
                            density,
                        )
                    };
                    e3 += super::time_odd_exchange::beta_correction(
                        odd,
                        0,
                        slot_odd,
                        &mut derivative,
                    )?;
                }
                // beta = -d^3 E / dF^3, the SAME sign convention the static
                // route and the polarizability carry.
                tensor[a][b][c] = -e3;
            }
        }
    }
    Ok((tensor, solve_count, converged, max_residual))
}

/// The worst residual of the FULL 6-index-permutation (Kleinman) symmetry,
/// relative to the tensor's own scale.
fn full_permutation_residual(tensor: &[[[f64; 3]; 3]; 3]) -> f64 {
    let scale = tensor
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if scale <= 0.0 {
        return 0.0;
    }
    let mut worst = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let reference = tensor[a][b][c];
                for permuted in index_permutations([a, b, c]) {
                    worst = worst
                        .max((reference - tensor[permuted[0]][permuted[1]][permuted[2]]).abs());
                }
            }
        }
    }
    worst / scale
}

/// The two permutation residuals that ARE identities at these arguments,
/// measured APART because the assembly treats them differently.
///
/// Returned as `(intrinsic, overall)`; the distinction is the `gamma` module's
/// (theory §24.6) one order down, and the reason is the same: swapping the two
/// INPUT legs substitutes literally the same cached objects, while swapping an
/// input leg with the OUTPUT leg moves a density from inside the kernel to the
/// contracted slot.
/// # Why the COUNTS are returned, and why they matter more here than for
/// `gamma`
///
/// At second order most standard argument sets admit NO swap at all: an
/// output-leg swap needs `-omega_sigma` to equal one of the inputs, which
/// `(-2w; w, w)`, `(-w; w, 0)` and `(0; w, -w)` never do, and an input-leg
/// swap needs `w1 == w2`, which only SHG and the static tensor have. A residual
/// reported as `0.0` over ZERO comparisons is vacuous, and a caller reading it
/// as a passing measurement would be reading nothing. The counts make that
/// visible; `DynamicFirstHyperpolarizability` carries them and the gates assert
/// them.
fn permutation_residuals(
    tensor: &[[[f64; 3]; 3]; 3],
    frequencies: &BetaFrequencies,
) -> (f64, usize, f64, usize) {
    let legs = frequencies.leg_frequencies();
    let scale = tensor
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if scale <= 0.0 {
        return (0.0, 0, 0.0, 0);
    }
    let mut intrinsic = 0.0_f64;
    let mut intrinsic_count = 0usize;
    let mut overall = 0.0_f64;
    let mut overall_count = 0usize;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let axes = [a, b, c];
                let reference = tensor[a][b][c];
                for slot_i in 0..3 {
                    for slot_j in (slot_i + 1)..3 {
                        if legs[slot_i] != legs[slot_j] {
                            continue;
                        }
                        let mut swapped = axes;
                        swapped.swap(slot_i, slot_j);
                        let residual =
                            (reference - tensor[swapped[0]][swapped[1]][swapped[2]]).abs();
                        if slot_i == 0 {
                            overall = overall.max(residual);
                            overall_count += 1;
                        } else {
                            intrinsic = intrinsic.max(residual);
                            intrinsic_count += 1;
                        }
                    }
                }
            }
        }
    }
    (
        intrinsic / scale,
        intrinsic_count,
        overall / scale,
        overall_count,
    )
}

/// The 6 permutations of three indices.
fn index_permutations(indices: [usize; 3]) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity(6);
    for i in 0..3 {
        for j in 0..3 {
            if j == i {
                continue;
            }
            let k = 3 - i - j;
            out.push([indices[i], indices[j], indices[k]]);
        }
    }
    out
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "the frequency-dependent first hyperpolarizability requires the {what} on the \
         converged state"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::response::dynamic_hyperpolarizability::field_leg_at_frequency;
    use crate::parameters::ParameterStore;
    use crate::response::dynamic_polarizability::dynamic_polarizability;
    use crate::response::hyperpolarizability::analytic_hyperpolarizability;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    #[test]
    fn finite_incident_frequencies_cannot_request_an_infinite_output() {
        let error = BetaFrequencies::second_harmonic(9.5e307)
            .validate()
            .unwrap_err();
        assert!(
            error.to_string().contains("output (sum) frequency"),
            "{error}"
        );
    }

    #[test]
    fn difference_frequency_output_crosses_zero_with_the_correct_odd_leg() {
        use crate::hessian::cpscf::cpscf_analytic_kernel_apply;

        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 2,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.7],
                },
            ],
            1,
        )
        .unwrap();
        let options = tight_options();
        let mut state = calc.generate_scf_state(&molecule, options.clone()).unwrap();
        let (propagator, system) = restricted_system(&state).unwrap();
        assert_eq!(propagator.occupied().len(), 1);
        assert_eq!(propagator.virtuals().len(), 1);
        let (i, v) = (propagator.occupied()[0], propagator.virtuals()[0]);
        let gap = propagator.orbital_energies[v] - propagator.orbital_energies[i];
        let overlap = state.electronic_state.overlap.as_ref().unwrap();
        let sc = overlap.mul(&propagator.orbital_coefficients).unwrap();
        let sc_t = sc.transpose();
        let scale = frequency_shift_scale(&propagator).unwrap();
        let density = state.electronic_state.density.as_ref().unwrap();
        let fields = field_coupling_operators(&mut state.scc_potential, density).unwrap();
        let drive = propagator.fock_to_mo(&fields[2]).unwrap()[(v, i)];
        let mut unit = Matrix::zeros(2, 2);
        unit[(v, i)] = 1.0;
        let image = cpscf_analytic_kernel_apply(
            &state.electronic_state,
            &mut state.scc_potential,
            &options,
            &propagator.amplitudes_to_ao_density(&unit).unwrap(),
        )
        .unwrap();
        let coupled = gap + propagator.fock_to_mo(&image).unwrap()[(v, i)];

        let mut output_odd = Vec::new();
        let mut error = 0.0_f64;
        for detuning in [-0.01, 0.0, 0.01] {
            let plan = BetaFrequencyPlan::new(&BetaFrequencies::difference_frequency(
                0.06 + detuning,
                0.06,
            ));
            for slot in 0..3 {
                let frequency = plan.slot_frequency[slot];
                let (leg, (converged, _, _)) = field_leg_at_frequency(
                    &mut state,
                    &options,
                    &propagator,
                    &system,
                    &sc,
                    &sc_t,
                    &scale,
                    &fields,
                    2,
                    plan.groups[plan.slot_group[slot]],
                    &ResponseSolverConfig::default(),
                )
                .unwrap();
                assert!(converged);
                let signed =
                    SignedFirstOrder::time_even(&propagator, &leg.rotation, frequency).unwrap();
                // Invert the two coupled scalar equations directly.
                let determinant = gap * coupled - frequency * frequency;
                let expected_even = -drive * gap / determinant;
                let expected_odd = -drive * frequency / determinant;
                error = error.max((signed.even[(v, i)] - expected_even).abs());
                error = error.max((signed.odd[(v, i)] - expected_odd).abs());
                if slot == 0 {
                    output_odd.push(signed.odd[(v, i)]);
                }
            }
        }
        assert!(error < 1.0e-11, "direct two-equation error {error:e}");
        assert!(output_odd[0].abs() > 1.0e-4);
        assert_eq!(output_odd[1].to_bits(), 0);
        assert!((output_odd[0] + output_odd[2]).abs() < 1.0e-13);
        println!(
            "difference-frequency output odd rotations {output_odd:?}, direct error {error:.3e}"
        );
    }

    /// The `gamma` module's fixture, verbatim — so the two oracles are
    /// measured on the same molecule and a difference between them cannot be
    /// attributed to the input.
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

    /// The scale of the components index permutations can actually MOVE — the
    /// tensor without its `beta_aaa` diagonal. A dispersion or permutation
    /// gate read on a tensor whose mixed families vanish is vacuous.
    fn mixed_index_scale(tensor: &[[[f64; 3]; 3]; 3]) -> f64 {
        let mut worst = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    if a == b && b == c {
                        continue;
                    }
                    worst = worst.max(tensor[a][b][c].abs());
                }
            }
        }
        worst
    }

    #[test]
    fn molecular_beta_vector_uses_the_static_molecular_normalization() {
        use super::super::hyperpolarizability::molecular_beta_vector_z;
        let mut beta = [[[0.0; 3]; 3]; 3];
        beta[2][2][2] = 5.0;
        assert_eq!(molecular_beta_vector_z(&beta), 5.0);
        // One mixed-index set has three different Cartesian orderings.
        beta[2][0][0] = 1.0;
        beta[0][2][0] = 2.0;
        beta[0][0][2] = 6.0;
        assert_eq!(molecular_beta_vector_z(&beta), 8.0);
    }

    /// GATE B1: all three leg frequencies zero must reproduce the STATIC
    /// tensor BIT FOR BIT, in the same THREE solves.
    ///
    /// This is an identity and not a tolerance because `w = 0` SKIPS the
    /// frequency term in [`field_leg_at_frequency`] rather than adding an
    /// exact zero, and the assembly below it is the static route's body term
    /// for term. It says nothing about the frequency bookkeeping — at `w = 0`
    /// every label collapses — which is why GATE B3 exists.
    #[test]
    fn the_static_arguments_reproduce_the_static_beta_bit_for_bit() {
        let molecule = water();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let statics =
            analytic_hyperpolarizability(&calculator, &molecule, &scf).expect("static beta");
        let dynamic = dynamic_first_hyperpolarizability(
            &calculator,
            &molecule,
            &scf,
            &BetaFrequencies::static_limit(),
            &DynamicBetaOptions::default(),
        )
        .expect("beta at zero frequency");
        assert_eq!(
            dynamic.solve_count, 3,
            "the static arguments must spend the SAME three solves the static route does, or \
             the identity below is a coincidence; spent {}",
            dynamic.solve_count
        );
        let mut differing = 0usize;
        let mut compared = 0usize;
        let mut worst_gap = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    compared += 1;
                    let lhs = dynamic.tensor[a][b][c];
                    let rhs = statics.tensor[a][b][c];
                    worst_gap = worst_gap.max((lhs - rhs).abs());
                    if lhs.to_bits() != rhs.to_bits() {
                        differing += 1;
                    }
                }
            }
        }
        let mixed = mixed_index_scale(&dynamic.tensor);
        println!(
            "beta static limit: max|beta| {:.6e}, largest MIXED-index component {mixed:.6e}, \
             beta_z {:.6e}, worst |dynamic - static| {worst_gap:.3e}, components differing in \
             any bit: {differing}/{compared}",
            dynamic.max_abs(),
            dynamic.vector_z()
        );
        assert_eq!(dynamic.vector_z().to_bits(), statics.vector_z().to_bits());
        assert_eq!(compared, 27, "the comparison must cover all 27 components");
        assert!(
            dynamic.max_abs() > 1.0e-3,
            "vacuous fixture: max|beta| = {:.3e}",
            dynamic.max_abs()
        );
        assert!(
            mixed > 1.0e-3 * dynamic.max_abs(),
            "the fixture has no resolvable mixed-index components ({mixed:.3e} against {:.3e}), \
             so every permutation gate on it would be vacuous",
            dynamic.max_abs()
        );
        assert_eq!(
            differing, 0,
            "the static arguments must reproduce the static tensor BIT for bit; {differing} of \
             27 components did not (worst gap {worst_gap:.3e})"
        );
        // Kleinman IS a symmetry at zero frequency, and the dispersion
        // measure must say so.
        println!(
            "beta static limit: Kleinman dispersion {:.3e}, intrinsic {:.3e}, overall {:.3e}",
            dynamic.kleinman_dispersion,
            dynamic.intrinsic_asymmetry,
            dynamic.overall_permutation_residual
        );
        assert!(
            dynamic.kleinman_dispersion < 1.0e-8,
            "at zero frequency the Kleinman residual IS an error bar and must be small, got \
             {:.3e}",
            dynamic.kleinman_dispersion
        );
    }

    /// GATE B2: the six processes are ONE object, their arguments obey the sum
    /// rule, each one is classified from its arguments rather than from the
    /// constructor that made it, and the process NAME travels with every
    /// tensor.
    ///
    /// No SCF: this is a statement about the arguments.
    #[test]
    fn every_process_is_named_by_its_arguments_and_obeys_the_sum_rule() {
        let w = 0.03_f64;
        let cases: [(BetaFrequencies, &str, [f64; 3]); 6] = [
            (BetaFrequencies::static_limit(), "static", [0.0, 0.0, 0.0]),
            (
                BetaFrequencies::second_harmonic(w),
                "second-harmonic generation (SHG)",
                [-2.0 * w, w, w],
            ),
            (
                BetaFrequencies::electro_optic(w),
                "electro-optic Pockels effect (EOPE)",
                [-w, w, 0.0],
            ),
            (
                BetaFrequencies::optical_rectification(w),
                "optical rectification (OR)",
                [0.0, w, -w],
            ),
            (
                BetaFrequencies::sum_frequency(w, 2.0 * w),
                "sum-frequency generation (SFG)",
                [-3.0 * w, w, 2.0 * w],
            ),
            (
                BetaFrequencies::difference_frequency(2.0 * w, w),
                "difference-frequency generation (DFG)",
                [-w, 2.0 * w, -w],
            ),
        ];
        let mut checked = 0usize;
        for (frequencies, process, legs) in cases {
            frequencies.validate().expect("the sum rule");
            let got = frequencies.leg_frequencies();
            for (slot, (a, b)) in got.iter().zip(legs.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1.0e-15 * b.abs().max(1.0),
                    "{}: leg {slot} is {a}, expected {b}",
                    frequencies.label()
                );
            }
            assert_eq!(
                frequencies.process(),
                process,
                "{} was classified as {}",
                frequencies.label(),
                frequencies.process()
            );
            let sum: f64 = got.iter().sum();
            assert!(
                sum.abs() <= 1.0e-15 * got.iter().fold(1.0_f64, |m, v| m.max(v.abs())),
                "{}: the three leg frequencies sum to {sum:.3e}",
                frequencies.label()
            );
            println!(
                "beta arguments: {} | objects: {}",
                frequencies.process_label(),
                frequencies.object_frequency_line()
            );
            checked += 1;
        }
        assert_eq!(checked, 6, "all six processes must be exercised");
        // `sum_frequency` with two equal frequencies IS second-harmonic
        // generation, and the classification must say so rather than repeat
        // the constructor's name.
        assert_eq!(
            BetaFrequencies::sum_frequency(w, w).process(),
            "second-harmonic generation (SHG)"
        );
        assert_eq!(
            BetaFrequencies::difference_frequency(w, w).process(),
            "optical rectification (OR)"
        );
        // A non-finite argument is InvalidInput, never a NaN tensor.
        assert!(
            BetaFrequencies::second_harmonic(f64::NAN)
                .validate()
                .is_err()
        );
    }

    /// `alpha_{ab}(w)` at a FINITE static field — the oracle's only
    /// ingredient, and the same helper the `gamma` module's GATE 8 uses one
    /// difference deeper.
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

    /// The field difference divides by `h`, so a converged-density wobble of
    /// `d` reaches the comparison as `d / h`. Same tolerances the `gamma`
    /// module's oracle uses, and for the same reason.
    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        options
    }

    /// `d alpha_{ab}(w) / dF_c` by central differences. Finite differences,
    /// inside a test, as an ORACLE — never a production value.
    fn first_field_difference_of_alpha(
        molecule: &Molecule,
        omega: f64,
        step: f64,
    ) -> [[[f64; 3]; 3]; 3] {
        let mut out = [[[0.0_f64; 3]; 3]; 3];
        for c in 0..3 {
            let mut plus = [0.0; 3];
            plus[c] = step;
            let mut minus = [0.0; 3];
            minus[c] = -step;
            let up = alpha_at_field(molecule, plus, omega);
            let down = alpha_at_field(molecule, minus, omega);
            for a in 0..3 {
                for b in 0..3 {
                    out[a][b][c] = (up[a][b] - down[a][b]) / (2.0 * step);
                }
            }
        }
        out
    }

    /// One `(analytic, oracle)` comparison at one set of arguments: the
    /// difference sequence's own convergence order, and the gap to its
    /// Richardson extrapolant.
    fn oracle_against(
        molecule: &Molecule,
        analytic: &DynamicFirstHyperpolarizability,
        omega: f64,
        step: f64,
    ) -> (f64, f64, (usize, usize, usize), f64, f64) {
        let scale = analytic.max_abs();
        let coarse = first_field_difference_of_alpha(molecule, omega, step);
        let middle = first_field_difference_of_alpha(molecule, omega, step / 2.0);
        let fine = first_field_difference_of_alpha(molecule, omega, step / 4.0);
        // The component whose truncation coefficient dominates, chosen by the
        // FIRST difference of the sequence and then HELD FIXED. A maximum
        // taken independently at each step is not a smooth function of `h`:
        // when the arg-max moves, its ratio is not the ratio of any one error.
        let mut pivot = (0, 0, 0);
        let mut first = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let delta = (coarse[a][b][c] - middle[a][b][c]).abs();
                    if delta > first {
                        first = delta;
                        pivot = (a, b, c);
                    }
                }
            }
        }
        let (pa, pb, pc) = pivot;
        let second = (middle[pa][pb][pc] - fine[pa][pb][pc]).abs();
        assert!(
            second > 0.0,
            "the difference sequence stopped moving at w = {omega}; there is no order to measure"
        );
        let mut gap = 0.0_f64;
        let mut gap_at = (0, 0, 0);
        let mut gap_extrapolant = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let extrapolated = (4.0 * fine[a][b][c] - middle[a][b][c]) / 3.0;
                    let difference = (analytic.tensor[a][b][c] - extrapolated).abs();
                    if difference > gap {
                        gap = difference;
                        gap_at = (a, b, c);
                        gap_extrapolant = extrapolated;
                    }
                }
            }
        }
        (
            first / second,
            gap / scale,
            gap_at,
            analytic.tensor[gap_at.0][gap_at.1][gap_at.2],
            gap_extrapolant,
        )
    }

    /// GATE B3: the electro-optic arguments `beta(-w; w, 0)` against the
    /// FIRST static-field difference of the analytic `alpha(w)` — the oracle
    /// GATE 8 of the `gamma` module differences twice.
    ///
    /// # Two questions, kept apart
    ///
    /// 1. **Is the difference converging, and at what order?** Measured
    ///    WITHOUT the analytic value, as the sequence's own self-convergence
    ///    `|D(h) - D(h/2)| / |D(h/2) - D(h/4)| -> 4` on one HELD-FIXED
    ///    component. If the analytic tensor were wrong this would still read
    ///    4.
    /// 2. **Does it converge to the analytic tensor?** The gap to the
    ///    Richardson extrapolant `(4 D(h/4) - D(h/2)) / 3`.
    ///
    /// # The verdict it returned before signed dynamic-response legs (measured on the
    /// # unmodified tree, commit 9235134)
    ///
    /// This gate was written as a DISCRIMINATOR: `beta` has no second-order
    /// pair and shares `field_leg_at_frequency` with `gamma`, so a reproduced
    /// `w^2` law would put the `O(w^2)` defect of theory §24.9 in the leg and
    /// exactness would put it in the pair machinery. Measured:
    ///
    /// | `w` | self-convergence | gap to the extrapolant | ratio on doubling |
    /// |---|---|---|---|
    /// | 0.00 | 4.0003 | 2.286e-9 | — |
    /// | 0.01 | 4.0003 | 7.431e-5 | — |
    /// | 0.02 | 4.0003 | 2.974e-4 | 4.002 |
    /// | 0.04 | 4.0003 | 1.192e-3 | 4.007 |
    ///
    /// The `2n+1` route INHERITED the defect with the `w^2` law (the static
    /// leg agrees to 2.3e-9, so the finite-`w` gap is four to six orders
    /// above the floor): the verdict is "the LEG". Theory §24.10.3 says precisely where: not in the leg's
    /// solve, density, Fock or multiplier (all `Z`, which is why `alpha(w)`
    /// is exact), but in its ROTATION FACTOR, which every bilinear product of
    /// the table must take as the ket `X = Z + D` and the bra `Y = Z - D`.
    /// The verdict does NOT exonerate the pair machinery — `beta` cannot see
    /// it — and theory §24.10.4 shows the `gamma` pairs needed their own odd
    /// sector too.
    ///
    /// # After signed dynamic-response legs
    ///
    /// The gap must sit at the static floor at EVERY frequency of the ladder,
    /// under the bound the `w = 0` calibration leg has always carried.
    /// Measured after: 2.286e-9, 2.286e-9, 2.287e-9, 2.290e-9, 2.301e-9 at
    /// `w = 0, 0.005, 0.01, 0.02, 0.04` (1.00–1.01 x the floor, the worst
    /// component `beta_zzz` — the floor's own — at every `w`).
    #[test]
    fn the_electro_optic_oracle_closes_at_every_frequency() {
        let molecule = water();
        let calculator = calculator();
        let scf = tight_options();
        let options = DynamicBetaOptions::default();
        let step = 8.0e-3_f64;
        let mut gaps: Vec<(f64, f64)> = Vec::new();
        for omega in [0.0_f64, 0.005, 0.01, 0.02, 0.04] {
            let analytic = dynamic_first_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &BetaFrequencies::electro_optic(omega),
                &options,
            )
            .expect("beta(-w; w, 0)");
            assert!(
                analytic.converged,
                "a beta leg did not converge at w = {omega}"
            );
            let (ratio, gap, at, value, extrapolant) =
                oracle_against(&molecule, &analytic, omega, step);
            println!(
                "BETA-EOPE oracle at w = {omega:.3}: self-convergence {ratio:.4}, worst gap \
                 {gap:.3e} relative at beta[{}][{}][{}] (analytic {value:+.6e} vs extrapolant \
                 {extrapolant:+.6e}), max|beta| {:.6e}, solves {}",
                at.0,
                at.1,
                at.2,
                analytic.max_abs(),
                analytic.solve_count
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "the field-difference sequence at w = {omega} is not in its O(h^2) regime \
                 (self-convergence {ratio:.4} outside [3.5, 4.5]); nothing can be read off the \
                 gap"
            );
            assert_eq!(
                analytic.solve_count,
                if omega == 0.0 { 3 } else { 6 },
                "the electro-optic arguments spend three solves at w = 0 (one |w| group) and \
                 six above it (two groups); spent {}",
                analytic.solve_count
            );
            // GATE: at every frequency the analytic beta and the field
            // difference of alpha(w) are the same object.
            assert!(
                gap < 1.0e-5,
                "w = {omega}: the analytic beta and the field difference of alpha(w) disagree \
                 by {gap:.3e}, above the extrapolation floor"
            );
            gaps.push((omega, gap));
        }
        // No w^2 law left.
        let floor = gaps[0].1;
        for (omega, gap) in &gaps[1..] {
            println!(
                "BETA-EOPE w = {omega:.3}: gap {gap:.3e} = {:.2} x the static floor {floor:.3e}",
                gap / floor
            );
            assert!(
                *gap <= 1.5 * floor.max(1.0e-12),
                "w = {omega}: the gap {gap:.3e} is not at the static floor {floor:.3e}"
            );
        }
    }

    #[test]
    fn damping_requires_a_positive_finite_width() {
        for width in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                DynamicBetaOptions {
                    damping: Some(width),
                    ..Default::default()
                }
                .validate(),
                Err(GxtbError::InvalidInput(_))
            ));
        }
        DynamicBetaOptions {
            damping: Some(0.001),
            ..Default::default()
        }
        .validate()
        .unwrap();
    }

    /// GATE B5: at SHG arguments the two INPUT legs carry the same frequency,
    /// so the input-leg permutation is a structural identity (a GATE), while
    /// the full Kleinman residual is DISPERSION and must GROW with `w`.
    ///
    /// Both halves are non-vacuous: the mixed-index scale is asserted, and the
    /// dispersion is compared across two frequencies rather than against a
    /// tolerance.
    #[test]
    fn the_input_leg_permutation_is_a_gate_and_kleinman_is_dispersion() {
        let molecule = water();
        let calculator = calculator();
        let scf = GeneratedScfOptions::default();
        let options = DynamicBetaOptions::default();
        let mut dispersions = Vec::new();
        for omega in [0.02_f64, 0.04] {
            let beta = dynamic_first_hyperpolarizability(
                &calculator,
                &molecule,
                &scf,
                &BetaFrequencies::second_harmonic(omega),
                &options,
            )
            .expect("SHG beta");
            let mixed = mixed_index_scale(&beta.tensor);
            println!(
                "BETA-SHG at w = {omega:.3}: max|beta| {:.6e}, mixed {mixed:.6e}, Kleinman \
                 dispersion {:.3e}, intrinsic {:.3e} over {} entries, overall {:.3e} over {} \
                 entries, solves {}, process {}",
                beta.max_abs(),
                beta.kleinman_dispersion,
                beta.intrinsic_asymmetry,
                beta.intrinsic_comparisons,
                beta.overall_permutation_residual,
                beta.overall_comparisons,
                beta.solve_count,
                beta.frequencies.process()
            );
            assert!(
                mixed > 1.0e-3 * beta.max_abs(),
                "vacuous: no resolvable mixed-index component ({mixed:.3e})"
            );
            // NON-VACUITY first: the residual below means nothing unless
            // entries were actually compared.
            assert_eq!(
                beta.intrinsic_comparisons, 27,
                "at SHG arguments the two input legs carry the same frequency, so every one of \
                 the 27 components must admit the input-leg swap; {} did",
                beta.intrinsic_comparisons
            );
            assert_eq!(
                beta.overall_comparisons, 0,
                "SHG has no output-leg swap to perform (-2w is never +w), so a non-zero count \
                 here means the frequency bookkeeping changed"
            );
            assert!(
                beta.intrinsic_asymmetry < 1.0e-12,
                "the two SHG input legs are the same cached objects, so exchanging them is \
                 structural; residual {:.3e}",
                beta.intrinsic_asymmetry
            );
            // The process and its arguments must travel with the tensor.
            assert!(
                beta.warnings
                    .iter()
                    .any(|line| line.contains(&beta.frequencies.process_label())),
                "no warning line carries the process and its argument list"
            );
            dispersions.push((omega, beta.kleinman_dispersion));
        }
        assert_eq!(dispersions.len(), 2);
        assert!(
            dispersions[1].1 > 2.0 * dispersions[0].1,
            "Kleinman dispersion must GROW with the frequency (it is dispersion, not error): \
             {:.3e} at w = {} against {:.3e} at w = {}",
            dispersions[1].1,
            dispersions[1].0,
            dispersions[0].1,
            dispersions[0].0
        );
    }
}
