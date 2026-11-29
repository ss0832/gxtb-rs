// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Anharmonic INFRARED and RAMAN intensities — beyond the double-harmonic
//! approximation (design §11d).
//!
//! The double-harmonic intensity of `vibrational.rs` makes two
//! approximations at once, and this module removes both, separately and
//! visibly:
//!
//! * **mechanical anharmonicity** — the vibrational wavefunctions are not
//!   harmonic, because the potential carries the cubic force constants
//!   `Φ_ijk`. Overtones and combination bands are FORBIDDEN in the harmonic
//!   oscillator and become allowed only through this;
//! * **electrical anharmonicity** — the property surface is not linear in
//!   the normal coordinates. `μ(q)` and `α(q)` carry second (and, for the
//!   dipole, third) derivatives, which again make overtones and combinations
//!   allowed on their own.
//!
//! Every number this module reports says which of the two it contains
//! ([`AnharmonicContent`]), because "anharmonic intensity" without that
//! statement is not a defined quantity.
//!
//! # The construction, and its truncation
//!
//! Working in DIMENSIONLESS normal coordinates (the convention of
//! [`super::vpt2`], frequencies in cm⁻¹), the perturbation is the cubic
//! force field
//!
//! ```text
//!   V = (1/6) Σ_ijk φ_ijk q_i q_j q_k
//! ```
//!
//! and the vibrational states are taken to FIRST ORDER in it by
//! Rayleigh–Schrödinger perturbation theory on the harmonic basis,
//!
//! ```text
//!   |n⟩ → |n⟩ + Σ_{m≠n} |m⟩ ⟨m|V|n⟩ / (E_n − E_m).
//! ```
//!
//! The property surface is truncated at second order (third for `μ` when
//! [`AnharmonicIntensityOptions::third_dipole_derivative`] is set):
//!
//! ```text
//!   P(q) = P₀ + Σ_i p_i q_i + ½ Σ_ij p_ij q_i q_j [+ (1/6) Σ_ijk p_ijk q_i q_j q_k]
//! ```
//!
//! and the transition moment is kept to first order in `V` as well:
//!
//! ```text
//!   M_{0→f} = ⟨f|P|0⟩ + ⟨f⁽¹⁾|P|0⟩ + ⟨f|P|0⁽¹⁾⟩.
//! ```
//!
//! `P₀` drops out exactly rather than by assumption: its two surviving terms
//! are `⟨f⁽¹⁾|0⟩ = ⟨f|V|0⟩/(E_f − E_0)` and
//! `⟨f|0⁽¹⁾⟩ = ⟨f|V|0⟩/(E_0 − E_f)`, which cancel — a constant dipole cannot
//! drive a transition, and the algebra says so.
//!
//! **This is a first-order treatment, not the complete VPT2 intensity term
//! list** ([Bloino and Barone](https://doi.org/10.1063/1.3695210)). The truncation is stated on every report and in
//! [`AnharmonicIntensityReport::messages`]; what is NOT done is second-order
//! wavefunction corrections and the `⟨f⁽¹⁾|P|0⁽¹⁾⟩` cross term.
//!
//! # From a transition moment to an intensity
//!
//! One rule serves both spectroscopies and reduces EXACTLY to the existing
//! double-harmonic convention of [`crate::vibrational`]. For a transition at
//! wavenumber `ν_f`, the EFFECTIVE mass-weighted property derivative is
//!
//! ```text
//!   T_f = √2 · s(ν_f) · M_{0→f},     s(ν) = √(ω_au(ν) · amu/mₑ),
//! ```
//!
//! and `T_f` is fed to the unchanged double-harmonic expressions
//! (`A = 974.8802 |T|²` km/mol; `S = 45ā² + 7γ²` in Å⁴/amu). That is the
//! Einstein prefactor's `ν_f` in disguise: `A ∝ ν_f |M|²`, and `s(ν_f)² ∝ ν_f`.
//!
//! **The frequency in the prefactor is the TRANSITION wavenumber, not the
//! harmonic one**, so switching BOTH anharmonicities off does not return the
//! harmonic intensity — it returns it scaled by `ν_f/ω_i`, because the band
//! really is at `ν_f`. That residual factor is an identity, not a
//! tolerance, and the gate
//! `tests/anharmonic_intensities.rs::the_double_harmonic_limit_is_the_harmonic_intensity_times_the_frequency_factor`
//! asserts it to round-off. Each band therefore reports the pure harmonic
//! value beside the anharmonic one
//! ([`AnharmonicBand::ir_double_harmonic_km_mol`]), so the two effects —
//! frequency factor and transition-moment change — are separable by the
//! reader rather than folded together.
//!
//! # Which property derivatives exist, and what happens when one does not
//!
//! | derivative | tuple | engine |
//! |---|---|---|
//! | `∂μ/∂q_i` | `(R, F)` | `response::apt` (analytic) |
//! | `∂²μ/∂q_i∂q_j` | `(R, R, F)` | [`crate::response::cubic_force::analytic_third_derivatives_along`] |
//! | `∂³μ/∂q_i∂q_j∂q_k` | `(R, R, R, F)` | [`crate::response::quartic_force::analytic_fourth_derivatives_along`] (opt-in: `nmodes³` quadruples) |
//! | `∂α/∂q_i` | `(R, F, F)` | `response::raman` (analytic) |
//! | `∂²α/∂q_i∂q_j` | `(R, R, F, F)` | [`crate::response::quartic_force::analytic_fourth_derivatives_along`] |
//! | `∂³α/∂q_i∂q_j∂q_k` | `(R, R, R, F, F)` | **no engine** — a FIFTH derivative |
//!
//! The last row is a typed
//! [`GxtbError::NotImplemented`](crate::error::GxtbError)
//! naming the missing surface, never a dropped term.
//!
//! # Resonances
//!
//! The first-order wavefunction divides by `E_n − E_m`, which vanishes on a
//! Fermi resonance. Those terms are REPORTED (the same [`Resonance`] type and
//! the same [`super::vpt2::RESONANCE_THRESHOLD_CM`] the fundamentals use) and
//! omitted, never clamped: a clamped denominator returns a finite, plausible,
//! meaningless intensity.

use std::collections::BTreeMap;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::response::cubic_force::{AnalyticCubicOptions, analytic_third_derivatives_along};
use crate::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
};
use crate::vibrational::IR_INTENSITY_KM_MOL;

use super::vpt2::{
    AMU_TO_ELECTRON_MASS, RESONANCE_THRESHOLD_CM, Resonance, omega_atomic,
    to_wavenumber_convention, vpt2_with_resonances,
};
use super::{AnharmonicOptions, AnharmonicRoute, HarmonicReference, mode_pattern, tightened};

/// Which anharmonicity a reported intensity CONTAINS.
///
/// Not a configuration echo: it is what actually entered the number. A run
/// that asked for the third dipole derivative and was refused reports
/// `electrical_third = false` and carries the refusal in the warnings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnharmonicContent {
    /// The first-order wavefunction correction from `Φ_ijk` entered.
    pub mechanical: bool,
    /// The SECOND property derivative (`μ_ij` / `α_ij`) entered.
    pub electrical_second: bool,
    /// The THIRD property derivative (`μ_ijk`) entered. Always `false` for
    /// Raman: `∂³α/∂q³` is a fifth energy derivative and has no engine.
    pub electrical_third: bool,
}

impl AnharmonicContent {
    /// A one-line description for reports.
    #[must_use]
    pub fn label(self) -> String {
        let mut parts: Vec<&str> = Vec::new();
        if self.mechanical {
            parts.push("mechanical");
        }
        if self.electrical_second {
            parts.push("electrical(2nd)");
        }
        if self.electrical_third {
            parts.push("electrical(3rd)");
        }
        if parts.is_empty() {
            "double-harmonic (no anharmonicity in the intensity)".to_string()
        } else {
            parts.join(" + ")
        }
    }
}

/// Which transition a reported band is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionKind {
    /// `0 → 1_i`.
    Fundamental(usize),
    /// `0 → 2_i`. Forbidden in the double-harmonic approximation.
    Overtone(usize),
    /// `0 → 1_i 1_j`, `i < j`. Forbidden in the double-harmonic
    /// approximation.
    Combination(usize, usize),
}

impl TransitionKind {
    /// `1_3`, `2_3`, `1_1+1_3` — the assignment, 0-based mode indices.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Fundamental(i) => format!("1_{i}"),
            Self::Overtone(i) => format!("2_{i}"),
            Self::Combination(i, j) => format!("1_{i}+1_{j}"),
        }
    }
}

/// One vibrational band with its anharmonic intensity.
#[derive(Clone, Debug)]
pub struct AnharmonicBand {
    /// Which transition.
    pub kind: TransitionKind,
    /// The VPT2 transition wavenumber (cm⁻¹).
    pub wavenumber_cm: f64,
    /// The harmonic transition wavenumber (cm⁻¹): `ω_i`, `2ω_i`, `ω_i+ω_j`.
    /// The difference from `wavenumber_cm` is the MECHANICAL anharmonicity of
    /// the ENERGY, which is present whatever the intensity contains.
    pub harmonic_cm: f64,
    /// Anharmonic IR intensity (km/mol), when `--ir` data was available.
    pub ir_km_mol: Option<f64>,
    /// The DOUBLE-HARMONIC intensity of the same band (km/mol): the harmonic
    /// fundamental value for a fundamental, and exactly `0.0` for an overtone
    /// or a combination, which is what "forbidden" means. Reported beside the
    /// anharmonic number so the correction is visible rather than implied.
    pub ir_double_harmonic_km_mol: Option<f64>,
    /// Anharmonic Raman activity (Å⁴/amu).
    pub raman_a4_amu: Option<f64>,
    /// The double-harmonic Raman activity of the same band (Å⁴/amu).
    pub raman_double_harmonic_a4_amu: Option<f64>,
    /// Raman depolarization ratio of the anharmonic transition tensor.
    pub raman_depolarization: Option<f64>,
    /// What entered the two anharmonic numbers.
    pub content: AnharmonicContent,
}

/// Options of the anharmonic intensity evaluation.
#[derive(Clone, Debug)]
pub struct AnharmonicIntensityOptions {
    /// Infrared intensities (the APT and `∂²μ/∂q∂q`).
    pub ir: bool,
    /// Raman activities (`∂α/∂R` and `∂²α/∂q∂q`).
    pub raman: bool,
    /// Include the MECHANICAL anharmonicity (the first-order wavefunction
    /// correction from `Φ_ijk`).
    pub mechanical: bool,
    /// Include the ELECTRICAL anharmonicity (the second property
    /// derivatives).
    pub electrical: bool,
    /// Also include the THIRD dipole derivative `∂³μ/∂q³`
    /// (`(R, R, R, F)` on the `2n+2` engine).
    ///
    /// OFF by default because it costs `nmodes(nmodes+1)(nmodes+2)/6 · 3`
    /// quadruples on top of everything else, each ~30 frozen-functional
    /// evaluations. There is no Raman counterpart at any cost: `∂³α/∂q³` is
    /// a fifth energy derivative.
    pub third_dipole_derivative: bool,
    /// Report overtones `0 → 2_i`.
    pub overtones: bool,
    /// Report combination bands `0 → 1_i 1_j`.
    pub combinations: bool,
}

impl Default for AnharmonicIntensityOptions {
    fn default() -> Self {
        Self {
            ir: true,
            raman: false,
            mechanical: true,
            electrical: true,
            third_dipole_derivative: false,
            overtones: true,
            combinations: true,
        }
    }
}

/// An anharmonic intensity run.
#[derive(Clone, Debug)]
pub struct AnharmonicIntensityReport {
    /// The route that produced the FORCE FIELD behind both the transition
    /// energies and the mechanical anharmonicity of the intensities.
    ///
    /// [`AnharmonicRoute::ModeDifferenced`] here means the cubic constants
    /// driving the wavefunction corrections are differences of analytic
    /// Hessians, not the `2n+1` tensor — the same statement the fundamentals
    /// carry, repeated because an intensity built on a differenced force
    /// field must not report itself as an analytic one.
    pub route: AnharmonicRoute,
    /// The bands, fundamentals first, then overtones, then combinations.
    pub bands: Vec<AnharmonicBand>,
    /// Near-singular denominators met while building the wavefunction
    /// corrections. NON-EMPTY means the intensities of the modes listed are
    /// not trustworthy.
    pub resonances: Vec<Resonance>,
    /// Every leg / pair solve behind the property derivatives converged.
    pub converged: bool,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Harmonic-oscillator algebra on a sparse occupation basis
// ---------------------------------------------------------------------------

/// A harmonic basis state as occupation numbers, one per RETAINED mode.
type BasisState = Vec<usize>;

/// A vibrational vector: `Σ c_s |s⟩`, ordered so every sum is deterministic.
type Vector = BTreeMap<BasisState, f64>;

fn ket(state: BasisState) -> Vector {
    let mut out = Vector::new();
    out.insert(state, 1.0);
    out
}

/// `q_m |v⟩` in the DIMENSIONLESS convention:
/// `q|n⟩ = √(n/2)|n−1⟩ + √((n+1)/2)|n+1⟩`.
fn apply_q(mode: usize, input: &Vector, out: &mut Vector, scale: f64) {
    for (state, coefficient) in input {
        let n = state[mode];
        if n > 0 {
            let mut lowered = state.clone();
            lowered[mode] = n - 1;
            *out.entry(lowered).or_insert(0.0) += scale * coefficient * (n as f64 / 2.0).sqrt();
        }
        // No occupation ceiling is needed: the highest state reachable from
        // `|0⟩` is three quanta from `V` plus three from a cubic property
        // surface, so the basis this module ever touches is bounded by
        // construction rather than by a cut.
        let mut raised = state.clone();
        raised[mode] = n + 1;
        *out.entry(raised).or_insert(0.0) += scale * coefficient * ((n + 1) as f64 / 2.0).sqrt();
    }
}

/// `Σ_i ω_i v_i` — the harmonic excitation energy of a state (cm⁻¹). The
/// zero-point term cancels in every denominator, so it is not carried.
fn harmonic_excitation(state: &BasisState, omega: &[f64]) -> f64 {
    state
        .iter()
        .zip(omega)
        .map(|(&quanta, &frequency)| quanta as f64 * frequency)
        .sum()
}

/// `V|v⟩` with `V = (1/6) Σ_ijk φ_ijk q_i q_j q_k` (cm⁻¹).
fn cubic_on(phi: &[Vec<Vec<f64>>], state: &BasisState) -> Vector {
    let nmodes = phi.len();
    let base = ket(state.clone());
    let mut out = Vector::new();
    for k in 0..nmodes {
        let mut after_k = Vector::new();
        apply_q(k, &base, &mut after_k, 1.0);
        for j in 0..nmodes {
            let mut after_j = Vector::new();
            apply_q(j, &after_k, &mut after_j, 1.0);
            for i in 0..nmodes {
                let coefficient = phi[i][j][k] / 6.0;
                if coefficient == 0.0 {
                    continue;
                }
                apply_q(i, &after_j, &mut out, coefficient);
            }
        }
    }
    out
}

/// The first-order correction outside the variational polyad.
/// Any remaining near-singular denominator is reported and omitted.
fn first_order_correction(
    phi: &[Vec<Vec<f64>>],
    state: &BasisState,
    omega: &[f64],
    polyad: &[BasisState],
    resonances: &mut Vec<Resonance>,
) -> Vector {
    let energy = harmonic_excitation(state, omega);
    let mut out = Vector::new();
    for (other, coefficient) in cubic_on(phi, state) {
        if other == *state || coefficient == 0.0 || polyad.contains(&other) {
            continue;
        }
        let gap = energy - harmonic_excitation(&other, omega);
        if gap.abs() < RESONANCE_THRESHOLD_CM {
            let modes: Vec<usize> = other
                .iter()
                .zip(state)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(mode, _)| mode)
                .collect();
            resonances.push(Resonance {
                modes,
                combination: format!(
                    "E({}) - E({})",
                    occupation_label(state),
                    occupation_label(&other)
                ),
                gap_cm: gap,
            });
            continue;
        }
        out.insert(other, coefficient / gap);
    }
    out
}

/// `|1_0 2_2⟩` — a readable occupation label for a resonance report.
fn occupation_label(state: &BasisState) -> String {
    let parts: Vec<String> = state
        .iter()
        .enumerate()
        .filter(|&(_, &quanta)| quanta > 0)
        .map(|(mode, &quanta)| format!("{quanta}_{mode}"))
        .collect();
    if parts.is_empty() {
        "0".to_string()
    } else {
        parts.join(" ")
    }
}

/// `⟨left|right⟩`.
fn overlap(left: &Vector, right: &Vector) -> f64 {
    left.iter()
        .filter_map(|(state, coefficient)| right.get(state).map(|other| coefficient * other))
        .sum()
}

/// One Cartesian component of the property surface, in the DIMENSIONLESS
/// convention: `p_i`, `p_ij` and optionally `p_ijk`.
struct PropertySurface {
    first: Vec<f64>,
    second: Vec<Vec<f64>>,
    third: Option<Vec<Vec<Vec<f64>>>>,
}

impl PropertySurface {
    /// `P|v⟩` WITHOUT the constant term (which cancels exactly; module docs).
    fn apply(&self, input: &Vector, electrical: bool) -> Vector {
        let nmodes = self.first.len();
        let mut out = Vector::new();
        for i in 0..nmodes {
            if self.first[i] != 0.0 {
                apply_q(i, input, &mut out, self.first[i]);
            }
        }
        if !electrical {
            return out;
        }
        for j in 0..nmodes {
            let mut after_j = Vector::new();
            apply_q(j, input, &mut after_j, 1.0);
            for i in 0..nmodes {
                let coefficient = self.second[i][j] / 2.0;
                if coefficient != 0.0 {
                    apply_q(i, &after_j, &mut out, coefficient);
                }
            }
            if let Some(third) = self.third.as_ref() {
                for k in 0..nmodes {
                    let mut after_k = Vector::new();
                    apply_q(k, &after_j, &mut after_k, 1.0);
                    for i in 0..nmodes {
                        let coefficient = third[i][j][k] / 6.0;
                        if coefficient != 0.0 {
                            apply_q(i, &after_k, &mut out, coefficient);
                        }
                    }
                }
            }
        }
        out
    }
}

/// `s(ν) = √(ω_au · amu/mₑ)`: the factor between a mass-weighted normal
/// coordinate (`amu^½·bohr`) and the dimensionless one (module docs).
fn dimensionless_scale(frequency_cm: f64) -> f64 {
    (omega_atomic(frequency_cm) * AMU_TO_ELECTRON_MASS).sqrt()
}

fn transition_derivative_scale(wavenumber_cm: f64) -> Result<f64> {
    if !wavenumber_cm.is_finite() || wavenumber_cm < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "anharmonic absorption requires a nonnegative finite transition wavenumber; got {wavenumber_cm} cm^-1"
        )));
    }
    Ok(std::f64::consts::SQRT_2 * dimensionless_scale(wavenumber_cm))
}

// ---------------------------------------------------------------------------
// The property surfaces in the normal-mode basis
// ---------------------------------------------------------------------------

/// The dipole surface: one [`PropertySurface`] per Cartesian component,
/// already in the DIMENSIONLESS convention.
fn dipole_surfaces(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    reference: &HarmonicReference,
    patterns: &[Vec<[f64; 3]>],
    options: &AnharmonicIntensityOptions,
    log: &mut crate::features::ReportLog,
    converged: &mut bool,
) -> Result<[PropertySurface; 3]> {
    let nmodes = patterns.len();
    let omega = &reference.frequencies_cm;
    let scale: Vec<f64> = omega.iter().map(|&f| dimensionless_scale(f)).collect();

    // FIRST: the analytic atomic polar tensor, contracted with the modes.
    let apt = crate::response::apt::analytic_apt(calculator, molecule, scf)?;
    let mut first = [vec![0.0; nmodes], vec![0.0; nmodes], vec![0.0; nmodes]];
    for (mode, pattern) in patterns.iter().enumerate() {
        for (atom, displacement) in pattern.iter().enumerate() {
            for axis in 0..3 {
                for gamma in 0..3 {
                    first[gamma][mode] += apt[3 * atom + axis][gamma] * displacement[axis];
                }
            }
        }
        for gamma in 0..3 {
            first[gamma][mode] /= scale[mode];
        }
    }

    // SECOND: ∂²μ_γ/∂q_i∂q_j = −Φ(v_i, v_j, F_γ) — the (R, R, F) engine.
    let mut second = [
        vec![vec![0.0; nmodes]; nmodes],
        vec![vec![0.0; nmodes]; nmodes],
        vec![vec![0.0; nmodes]; nmodes],
    ];
    if options.electrical {
        let mut triples: Vec<[Slot; 3]> = Vec::new();
        let mut index = Vec::new();
        for i in 0..nmodes {
            for j in i..nmodes {
                for gamma in 0..3 {
                    triples.push([Slot::Pattern(i), Slot::Pattern(j), Slot::Field(gamma)]);
                    index.push((i, j, gamma));
                }
            }
        }
        let mixed = analytic_third_derivatives_along(
            calculator,
            molecule,
            scf,
            &AnalyticCubicOptions::default(),
            patterns,
            &triples,
        )?;
        *converged = *converged && mixed.converged;
        for line in &mixed.warnings {
            log.warn(format!("  {line}"));
        }
        for ((i, j, gamma), value) in index.into_iter().zip(mixed.values) {
            let element = -value / (scale[i] * scale[j]);
            second[gamma][i][j] = element;
            second[gamma][j][i] = element;
        }
        log.say(format!(
            "  dipole surface      = 2nd derivatives from the ANALYTIC (R,R,F) engine \
             ({} triples, {} leg solves)",
            triples.len(),
            mixed.leg_solves
        ));
    }

    // THIRD: ∂³μ_γ/∂q_i∂q_j∂q_k = −Φ(v_i, v_j, v_k, F_γ) on the 2n+2 engine.
    let mut third: [Option<Vec<Vec<Vec<f64>>>>; 3] = [None, None, None];
    if options.electrical && options.third_dipole_derivative {
        let mut quadruples: Vec<[Slot; 4]> = Vec::new();
        let mut index = Vec::new();
        for i in 0..nmodes {
            for j in i..nmodes {
                for k in j..nmodes {
                    for gamma in 0..3 {
                        quadruples.push([
                            Slot::Pattern(i),
                            Slot::Pattern(j),
                            Slot::Pattern(k),
                            Slot::Field(gamma),
                        ]);
                        index.push((i, j, k, gamma));
                    }
                }
            }
        }
        let mixed = analytic_fourth_derivatives_along(
            calculator,
            molecule,
            scf,
            &AnalyticQuarticOptions::default(),
            patterns,
            &quadruples,
        )?;
        *converged = *converged && mixed.converged;
        for line in &mixed.warnings {
            log.warn(format!("  {line}"));
        }
        let mut tables = [
            vec![vec![vec![0.0; nmodes]; nmodes]; nmodes],
            vec![vec![vec![0.0; nmodes]; nmodes]; nmodes],
            vec![vec![vec![0.0; nmodes]; nmodes]; nmodes],
        ];
        for ((i, j, k, gamma), value) in index.into_iter().zip(mixed.values) {
            let element = -value / (scale[i] * scale[j] * scale[k]);
            // The third derivative is symmetric in its three nuclear slots;
            // the engine evaluated one representative per unordered triple,
            // so the other orders are the SAME NUMBER scattered, never a
            // symmetrization of different ones.
            for [a, b, c] in [
                [i, j, k],
                [i, k, j],
                [j, i, k],
                [j, k, i],
                [k, i, j],
                [k, j, i],
            ] {
                tables[gamma][a][b][c] = element;
            }
        }
        let [x, y, z] = tables;
        third = [Some(x), Some(y), Some(z)];
        log.say(format!(
            "  dipole surface      = 3rd derivatives from the ANALYTIC (R,R,R,F) engine \
             ({} quadruples, {} leg + {} pair solves)",
            quadruples.len(),
            mixed.leg_solves,
            mixed.pair_solves
        ));
    }

    let [first_x, first_y, first_z] = first;
    let [second_x, second_y, second_z] = second;
    let [third_x, third_y, third_z] = third;
    Ok([
        PropertySurface {
            first: first_x,
            second: second_x,
            third: third_x,
        },
        PropertySurface {
            first: first_y,
            second: second_y,
            third: third_y,
        },
        PropertySurface {
            first: first_z,
            second: second_z,
            third: third_z,
        },
    ])
}

/// The polarizability surface: one [`PropertySurface`] per `(α, β)`
/// component, in the DIMENSIONLESS convention.
///
/// # Errors
/// [`AnharmonicIntensityOptions::third_dipole_derivative`] has no Raman
/// counterpart, and asking for one is refused by name: `∂³α/∂q³` is the
/// FIFTH energy derivative `(R, R, R, F, F)` and no engine reaches it.
fn polarizability_surfaces(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    reference: &HarmonicReference,
    patterns: &[Vec<[f64; 3]>],
    options: &AnharmonicIntensityOptions,
    log: &mut crate::features::ReportLog,
    converged: &mut bool,
) -> Result<Vec<Vec<PropertySurface>>> {
    let nmodes = patterns.len();
    let scale: Vec<f64> = reference
        .frequencies_cm
        .iter()
        .map(|&f| dimensionless_scale(f))
        .collect();

    let raman = crate::response::raman::analytic_raman_tensor(calculator, molecule, scf)?;
    *converged = *converged && raman.converged;
    for line in &raman.warnings {
        log.warn(format!("  {line}"));
    }
    let mut first = vec![vec![vec![0.0; nmodes]; 3]; 3];
    for (mode, pattern) in patterns.iter().enumerate() {
        for (atom, displacement) in pattern.iter().enumerate() {
            for axis in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        first[a][b][mode] +=
                            raman.dalpha_dr[3 * atom + axis][a][b] * displacement[axis];
                    }
                }
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                first[a][b][mode] /= scale[mode];
            }
        }
    }

    let mut second = vec![vec![vec![vec![0.0; nmodes]; nmodes]; 3]; 3];
    if options.electrical {
        let mut quadruples: Vec<[Slot; 4]> = Vec::new();
        let mut index = Vec::new();
        for i in 0..nmodes {
            for j in i..nmodes {
                for a in 0..3 {
                    for b in a..3 {
                        quadruples.push([
                            Slot::Pattern(i),
                            Slot::Pattern(j),
                            Slot::Field(a),
                            Slot::Field(b),
                        ]);
                        index.push((i, j, a, b));
                    }
                }
            }
        }
        let mixed = analytic_fourth_derivatives_along(
            calculator,
            molecule,
            scf,
            &AnalyticQuarticOptions::default(),
            patterns,
            &quadruples,
        )?;
        *converged = *converged && mixed.converged;
        for line in &mixed.warnings {
            log.warn(format!("  {line}"));
        }
        for ((i, j, a, b), value) in index.into_iter().zip(mixed.values) {
            // α_ab = −∂²E/∂F_a∂F_b, so ∂²α_ab/∂q_i∂q_j = −Φ(v_i, v_j, F_a, F_b).
            let element = -value / (scale[i] * scale[j]);
            for (row, col) in [(a, b), (b, a)] {
                second[row][col][i][j] = element;
                second[row][col][j][i] = element;
            }
        }
        log.say(format!(
            "  polarizability surface = 2nd derivatives from the ANALYTIC (R,R,F,F) engine \
             ({} quadruples, {} leg + {} pair solves)",
            quadruples.len(),
            mixed.leg_solves,
            mixed.pair_solves
        ));
    }

    let mut out = Vec::with_capacity(3);
    for a in 0..3 {
        let mut row = Vec::with_capacity(3);
        for b in 0..3 {
            row.push(PropertySurface {
                first: first[a][b].clone(),
                second: second[a][b].clone(),
                third: None,
            });
        }
        out.push(row);
    }
    Ok(out)
}

/// The missing fifth-derivative surface, by name.
///
/// Returned rather than silently omitted whenever a caller asks for the
/// third property derivative of a RAMAN intensity: the dipole has one
/// (`(R, R, R, F)`, the `2n+2` engine), the polarizability would need
/// `(R, R, R, F, F)`, and there is no fifth-derivative assembly in the
/// crate.
fn third_polarizability_derivative_refusal() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "the THIRD nuclear derivative of the polarizability, d3(alpha)/dq^3 — the \
                  electrical anharmonicity of the Raman intensities at cubic order. It is \
                  the FIFTH energy derivative (R, R, R, F, F); the highest assembly in the \
                  crate is the 2n+2 fourth derivative, which reaches (R, R, R, F) for the \
                  dipole and (R, R, F, F) for the polarizability"
            .to_string(),
        stage: "fifth-order energy derivatives (design §5): a 2n+3 / fifth-derivative assembly"
            .to_string(),
    }
}

// ---------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------

/// The VPT2 transition wavenumber of a band (cm⁻¹).
///
/// `E(v) = Σ_i ω_i(v_i+½) + Σ_{i≤j} x_ij (v_i+½)(v_j+½)`, so
/// `ΔE = Σ_i ω_i Δv_i + Σ_{i≤j} x_ij [(v_i+½)(v_j+½) − ¼]` — written out
/// once here for the three band types rather than three times in the caller.
fn transition_wavenumber(kind: TransitionKind, omega: &[f64], x: &[Vec<f64>]) -> f64 {
    let n = omega.len();
    let mut quanta = vec![0.0_f64; n];
    match kind {
        TransitionKind::Fundamental(i) => quanta[i] = 1.0,
        TransitionKind::Overtone(i) => quanta[i] = 2.0,
        TransitionKind::Combination(i, j) => {
            quanta[i] = 1.0;
            quanta[j] = 1.0;
        }
    }
    let mut value: f64 = (0..n).map(|i| omega[i] * quanta[i]).sum();
    for i in 0..n {
        for j in i..n {
            value += x[i][j] * ((quanta[i] + 0.5) * (quanta[j] + 0.5) - 0.25);
        }
    }
    value
}

/// The harmonic wavenumber of a band (cm⁻¹).
fn harmonic_wavenumber(kind: TransitionKind, omega: &[f64]) -> f64 {
    match kind {
        TransitionKind::Fundamental(i) => omega[i],
        TransitionKind::Overtone(i) => 2.0 * omega[i],
        TransitionKind::Combination(i, j) => omega[i] + omega[j],
    }
}

/// The final-state occupation vector of a band.
fn final_state(kind: TransitionKind, nmodes: usize) -> BasisState {
    let mut state = vec![0usize; nmodes];
    match kind {
        TransitionKind::Fundamental(i) => state[i] = 1,
        TransitionKind::Overtone(i) => state[i] = 2,
        TransitionKind::Combination(i, j) => {
            state[i] = 1;
            state[j] = 1;
        }
    }
    state
}

/// `M_{0→f} = ⟨f|P|0⟩ + ⟨f⁽¹⁾|P|0⟩ + ⟨f|P|0⁽¹⁾⟩` (module docs).
fn transition_moment(
    surface: &PropertySurface,
    ground: &Vector,
    ground_correction: &Vector,
    excited: &Vector,
    excited_correction: &Vector,
    electrical: bool,
) -> f64 {
    let on_ground = surface.apply(ground, electrical);
    let on_ground_correction = surface.apply(ground_correction, electrical);
    overlap(excited, &on_ground)
        + overlap(excited_correction, &on_ground)
        + overlap(excited, &on_ground_correction)
}

/// Anharmonic IR and Raman intensities (module docs) — the ONE entry point
/// the CLI, Python and ASE surfaces wrap.
///
/// Reuses the harmonic reference of the anharmonic force field, then computes the
/// analytic APT and/or `dα/dR`, and the mixed property derivatives named in
/// the module table. The Raman second derivative is the expensive one:
/// `6·N_modes(N_modes+1)/2` quadruples on the `2n+2` engine.
///
/// # Errors
/// Neither `ir` nor `raman` requested; no vibrational mode above the
/// frequency floor; a third-derivative request for Raman
/// (a typed `NotImplemented` naming fifth-order energy derivatives); whatever the force field
/// and the property engines refuse.
pub fn anharmonic_intensities(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    anharmonic: &AnharmonicOptions,
    intensity: &AnharmonicIntensityOptions,
) -> Result<AnharmonicIntensityReport> {
    if !intensity.ir && !intensity.raman {
        return Err(GxtbError::InvalidInput(
            "anharmonic intensities: neither IR nor Raman was requested".to_string(),
        ));
    }
    if intensity.raman && intensity.third_dipole_derivative && !intensity.ir {
        // Asking for the third derivative on a Raman-only run can only mean
        // the polarizability one, which does not exist.
        return Err(third_polarizability_derivative_refusal());
    }
    let mut log = crate::features::ReportLog::new();
    let tight = tightened(scf_options);

    // The force field also fixes the ROUTE, and with it whether the
    // mechanical anharmonicity below is analytic or differenced.
    let mut field_options = anharmonic.clone();
    field_options.include_quartic = true;
    let super::PreparedForceField {
        field: force_field,
        reference,
        resonant_quartic,
    } = super::prepare_force_field(calculator, molecule, scf_options, &field_options, true)?;
    for warning in &force_field.warnings {
        log.warn(warning.clone());
    }
    let route = force_field.route;
    log.say(String::new());
    log.say(format!(
        "anharmonic intensities: force-field route = {}",
        route.label()
    ));
    if route == AnharmonicRoute::ModeDifferenced && intensity.mechanical {
        log.warn(
            "  WARNING: the MECHANICAL anharmonicity of these intensities is driven by a \
             MODE-DIFFERENCED cubic force field, not the analytic 2n+1 tensor; the \
             intensities inherit that route's truncation and must not be read as analytic"
                .to_string(),
        );
    }

    // Reuse the force field's exact mode basis, including degenerate blocks.
    // This also avoids a second Hessian and SCF for the same geometry.
    let nmodes = reference.modes.len();
    if nmodes == 0 {
        return Err(GxtbError::InvalidInput(format!(
            "anharmonic intensities: no vibrational mode above {} cm^-1",
            anharmonic.minimum_frequency_cm
        )));
    }
    if reference.frequencies_cm.len() != force_field.frequencies_cm.len() {
        return Err(GxtbError::InvalidInput(
            "anharmonic intensities: the harmonic reference and the force field retained \
             different mode counts"
                .to_string(),
        ));
    }
    for (a, b) in reference
        .frequencies_cm
        .iter()
        .zip(&force_field.frequencies_cm)
    {
        if (a - b).abs() > 1.0e-6 * a.abs().max(1.0) {
            return Err(GxtbError::InvalidInput(format!(
                "anharmonic intensities: the harmonic reference ({a} cm^-1) disagrees with \
                 the force field's ({b} cm^-1); the mode patterns would index the wrong Phi"
            )));
        }
    }
    let omega = reference.frequencies_cm.clone();
    let patterns: Vec<Vec<[f64; 3]>> = (0..nmodes).map(|m| mode_pattern(&reference, m)).collect();

    // The VPT2 constants give the transition ENERGIES; they are present
    // whatever the intensity contains.
    let coriolis = super::reference_coriolis(molecule, &reference, scf_options)?;
    let vpt2 = vpt2_with_resonances(&force_field, coriolis.as_ref(), &resonant_quartic)?;
    log.say(if coriolis.is_some() {
        "  transition energies include the equilibrium J=0 Coriolis contribution"
    } else {
        "  transition energies use field-fixed Cartesian motion with librations"
    });

    // The cubic force field in the dimensionless convention: the mechanical
    // anharmonicity's only input.
    let phi = if intensity.mechanical {
        to_wavenumber_convention(&force_field.symmetrized(), &omega)
    } else {
        vec![vec![vec![0.0; nmodes]; nmodes]; nmodes]
    };

    let mut converged = force_field.provenance
        == crate::response::perturbation::Provenance::Analytic
        || matches!(
            force_field.provenance,
            crate::response::perturbation::Provenance::FiniteDifference { .. }
        );
    let dipole = if intensity.ir {
        Some(dipole_surfaces(
            calculator,
            molecule,
            &tight,
            &reference,
            &patterns,
            intensity,
            &mut log,
            &mut converged,
        )?)
    } else {
        None
    };
    let polarizability = if intensity.raman {
        Some(polarizability_surfaces(
            calculator,
            molecule,
            &tight,
            &reference,
            &patterns,
            intensity,
            &mut log,
            &mut converged,
        )?)
    } else {
        None
    };

    let content = AnharmonicContent {
        mechanical: intensity.mechanical,
        electrical_second: intensity.electrical,
        electrical_third: intensity.electrical && intensity.third_dipole_derivative,
    };
    log.say(format!("  intensity content   = {}", content.label()));
    log.say(
        "  truncation          = first-order wavefunction in Phi_ijk; property surface at \
         2nd order (3rd for mu on request). NOT the complete VPT2 intensity term list."
            .to_string(),
    );
    if intensity.raman && content.electrical_third {
        log.say(
            "  note: the 3rd property derivative entered the DIPOLE only; d3(alpha)/dq^3 is \
             a fifth energy derivative and has no engine (fifth-order energy derivatives)"
                .to_string(),
        );
    }

    let mut resonances = Vec::new();
    let ground = ket(vec![0usize; nmodes]);
    let ground_correction = if intensity.mechanical {
        first_order_correction(&phi, &vec![0usize; nmodes], &omega, &[], &mut resonances)
    } else {
        Vector::new()
    };

    let mut kinds: Vec<TransitionKind> = (0..nmodes).map(TransitionKind::Fundamental).collect();
    if intensity.overtones {
        kinds.extend((0..nmodes).map(TransitionKind::Overtone));
    }
    if intensity.combinations {
        for i in 0..nmodes {
            for j in (i + 1)..nmodes {
                kinds.push(TransitionKind::Combination(i, j));
            }
        }
    }

    let mut bands = Vec::with_capacity(kinds.len());
    for kind in kinds {
        let state = final_state(kind, nmodes);
        let mixed = vpt2.polyads.iter().find_map(|polyad| {
            polyad
                .occupations
                .iter()
                .position(|s| s == &state)
                .map(|i| (polyad, i))
        });
        let (excited, wavenumber_cm) = if let Some((polyad, column)) = mixed {
            let vector = polyad
                .occupations
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, s)| (s, polyad.amplitudes[i][column]))
                .collect();
            (vector, polyad.energies_cm[column])
        } else {
            (
                ket(state.clone()),
                transition_wavenumber(kind, &omega, &vpt2.x_matrix),
            )
        };
        let mut excited_correction = Vector::new();
        if intensity.mechanical {
            let occupations = mixed.map_or(&[][..], |(block, _)| block.occupations.as_slice());
            for (basis, amplitude) in &excited {
                for (other, coefficient) in
                    first_order_correction(&phi, basis, &omega, occupations, &mut resonances)
                {
                    *excited_correction.entry(other).or_default() += amplitude * coefficient;
                }
            }
        }
        let harmonic_cm = harmonic_wavenumber(kind, &omega);
        // The effective mass-weighted derivative of the module docs: one
        // rule for both spectroscopies, reducing to the double-harmonic
        // convention on a harmonic fundamental.
        let effective = transition_derivative_scale(wavenumber_cm)?;

        let (ir_km_mol, ir_double_harmonic_km_mol) = match dipole.as_ref() {
            Some(surfaces) => {
                let mut norm2 = 0.0;
                for surface in surfaces {
                    let moment = effective
                        * transition_moment(
                            surface,
                            &ground,
                            &ground_correction,
                            &excited,
                            &excited_correction,
                            intensity.electrical,
                        );
                    norm2 += moment * moment;
                }
                let harmonic = match kind {
                    TransitionKind::Fundamental(i) => {
                        let mut value = 0.0;
                        for surface in surfaces {
                            // The double-harmonic reference of the SAME band:
                            // the linear property term on the harmonic
                            // fundamental, put back into mass-weighted units.
                            let derivative = surface.first[i] * dimensionless_scale(omega[i]);
                            value += derivative * derivative;
                        }
                        IR_INTENSITY_KM_MOL * value
                    }
                    // Forbidden in the double-harmonic approximation — the
                    // number reported beside the anharmonic one is exactly
                    // zero, which is what makes the correction visible.
                    _ => 0.0,
                };
                (Some(IR_INTENSITY_KM_MOL * norm2), Some(harmonic))
            }
            None => (None, None),
        };

        let (raman_a4_amu, raman_double_harmonic_a4_amu, raman_depolarization) =
            match polarizability.as_ref() {
                Some(surfaces) => {
                    let mut tensor = [[0.0_f64; 3]; 3];
                    for (a, row) in surfaces.iter().enumerate() {
                        for (b, surface) in row.iter().enumerate() {
                            tensor[a][b] = effective
                                * transition_moment(
                                    surface,
                                    &ground,
                                    &ground_correction,
                                    &excited,
                                    &excited_correction,
                                    intensity.electrical,
                                );
                        }
                    }
                    let (activity, depolarization) = crate::vibrational::raman_activity_of(&tensor);
                    let harmonic = match kind {
                        TransitionKind::Fundamental(i) => {
                            let mut reference_tensor = [[0.0_f64; 3]; 3];
                            for (a, row) in surfaces.iter().enumerate() {
                                for (b, surface) in row.iter().enumerate() {
                                    reference_tensor[a][b] =
                                        surface.first[i] * dimensionless_scale(omega[i]);
                                }
                            }
                            crate::vibrational::raman_activity_of(&reference_tensor).0
                        }
                        _ => 0.0,
                    };
                    (Some(activity), Some(harmonic), Some(depolarization))
                }
                None => (None, None, None),
            };

        bands.push(AnharmonicBand {
            kind,
            wavenumber_cm,
            harmonic_cm,
            ir_km_mol,
            ir_double_harmonic_km_mol,
            raman_a4_amu,
            raman_double_harmonic_a4_amu,
            raman_depolarization,
            content,
        });
    }

    resonances.sort_by(|a, b| {
        a.gap_cm
            .abs()
            .partial_cmp(&b.gap_cm.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    resonances.dedup();
    if !resonances.is_empty() {
        log.warn(format!(
            "  WARNING: {} near-singular denominator(s) in the first-order wavefunction \
             corrections — the intensities of the modes listed are NOT trustworthy, and the \
             resonant terms were OMITTED rather than clamped:",
            resonances.len()
        ));
        for resonance in &resonances {
            log.say(format!(
                "    modes {:?}: {} = {:.2} cm^-1",
                resonance.modes, resonance.combination, resonance.gap_cm
            ));
        }
    }

    include_energy_resonances(&vpt2.resonances, &mut resonances, &mut log);
    let (messages, warnings) = log.into_parts();
    Ok(AnharmonicIntensityReport {
        route,
        bands,
        resonances,
        converged,
        messages,
        warnings,
    })
}

fn include_energy_resonances(
    energy: &[Resonance],
    resonances: &mut Vec<Resonance>,
    log: &mut crate::features::ReportLog,
) {
    for energy_resonance in energy {
        log.warn(format!("Transition energy resonance: modes {:?}, {} = {:.4} cm^-1; see the variational polyad energies and weights.",
            energy_resonance.modes, energy_resonance.combination, energy_resonance.gap_cm));
        if !resonances.contains(energy_resonance) {
            resonances.push(energy_resonance.clone());
        }
    }
}

#[cfg(test)]
mod resonance_report_tests {
    use super::*;


    #[test]
    fn mechanical_and_electrical_overtone_amplitudes_interfere_coherently() {
        let omega = [1000.0];
        let ground = ket(vec![0]);
        let excited = ket(vec![2]);
        let uncorrected = Vector::new();
        let moment = |cubic: f64, first: f64, second: f64, electrical| {
            let phi = vec![vec![vec![6.0 * cubic]]];
            let surface = PropertySurface {
                first: vec![first],
                second: vec![vec![second]],
                third: None,
            };
            let mut resonances = Vec::new();
            let ground_correction = first_order_correction(&phi, &vec![0], &omega, &[], &mut resonances);
            let excited_correction = first_order_correction(&phi, &vec![2], &omega, &[], &mut resonances);
            assert!(resonances.is_empty());
            if cubic == 0.0 {
                assert_eq!(ground_correction, uncorrected);
                assert_eq!(excited_correction, uncorrected);
            }
            transition_moment(
                &surface, &ground, &ground_correction, &excited, &excited_correction, electrical,
            )
        };
        let mechanical = moment(10.0, 0.2, -0.004, false);
        let electrical = moment(0.0, 0.2, -0.004, true);
        let destructive = moment(10.0, 0.2, -0.004, true);
        let constructive = moment(-10.0, 0.2, -0.004, true);
        let phase_reversed = moment(-10.0, -0.2, -0.004, true);
        let constructive_phase_reversed = moment(10.0, -0.2, -0.004, true);
        let exact = 0.2 * 10.0 / (omega[0] * 2.0_f64.sqrt());
        assert!((mechanical - exact).abs() < 1.0e-17);
        assert!((electrical + exact).abs() < 1.0e-17);
        assert!(destructive.abs() < 1.0e-17 && phase_reversed.abs() < 1.0e-17);
        let relative_intensity = (constructive / mechanical).powi(2);
        assert!((relative_intensity - 4.0).abs() < 1.0e-13);
        assert_eq!(constructive_phase_reversed.powi(2), constructive.powi(2));
        println!(
            "overtone moments: mechanical {mechanical:.9e}, electrical {electrical:.9e}, \
             destructive {destructive:.3e}, constructive intensity ratio {relative_intensity:.9}"
        );
    }

    #[test]
    fn mixed_polyad_states_only_receive_external_first_order_amplitudes() {
        let omega = [1500.0, 766.0];
        let mut phi = vec![vec![vec![0.0; 2]; 2]; 2];
        for (i, j, k) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
            phi[i][j][k] = 8.0;
        }
        let polyad = [vec![1, 0], vec![0, 2]];
        let mut diagnostics = Vec::new();
        let without_polyad = first_order_correction(&phi, &polyad[0], &omega, &[], &mut diagnostics);
        // <02|4 q0 q1^2|10> = 2 cm^-1, detuned by -32 cm^-1.
        assert!((without_polyad[&polyad[1]] - (2.0 / -32.0)).abs() < 1e-14);
        let mut mixed = Vector::new();
        for (basis, amplitude) in polyad.iter().zip([0.6, 0.8]) {
            for (other, coefficient) in
                first_order_correction(&phi, basis, &omega, &polyad, &mut diagnostics)
            {
                *mixed.entry(other).or_default() += amplitude * coefficient;
            }
        }
        assert!(polyad.iter().all(|basis| !mixed.contains_key(basis)));
        // |22> receives only the |10> contribution, 4/√2 over a -3032 gap.
        let external = 0.6 * 4.0 / (2.0_f64.sqrt() * -3032.0);
        assert!((mixed[&vec![2, 2]] - external).abs() < 1e-14);
        assert!(diagnostics.is_empty());
    }

    #[test]
    fn energy_resonances_survive_without_mechanical_intensity_terms() {
        let mut field = super::super::CubicForceConstants {
            frequencies_cm: vec![1000.0, 2000.0],
            cubic: vec![vec![vec![0.0; 2]; 2]; 2],
            quartic: Some(vec![vec![0.0; 2]; 2]),
            mode_step: 0.0,
            route: AnharmonicRoute::Analytic,
            provenance: crate::response::perturbation::Provenance::Analytic,
            max_residual: 0.0,
            warnings: vec![],
        };
        for (a, b, c) in [(0, 0, 1), (0, 1, 0), (1, 0, 0)] {
            field.cubic[a][b][c] = 1e-5;
        }
        let energies = super::super::vpt2::vpt2_fundamentals(&field).unwrap();
        assert_eq!(energies.resonances.len(), 1);
        assert_eq!(energies.resonances[0].gap_cm, 0.0);
        assert!(!energies.polyads.is_empty());
        for mut mechanical in [vec![], energies.resonances.clone()] {
            let mut log = crate::features::ReportLog::new();
            include_energy_resonances(&energies.resonances, &mut mechanical, &mut log);
            assert_eq!(mechanical, energies.resonances);
            let (_, warnings) = log.into_parts();
            assert_eq!(warnings.len(), 1);
            assert!(warnings[0].contains("Transition energy resonance"));
        }
    }
}

#[cfg(test)]
mod frequency_tests {
    use super::*;
    use crate::anharmonic::vpt2::HARTREE_TO_CM;

    #[test]
    fn soft_absorption_transitions_keep_their_physical_frequency_prefactor() {
        let harmonic_wavenumber = 0.5;
        let fundamental_derivative = 0.3;
        let dipole_moment = fundamental_derivative
            / (2.0 * harmonic_wavenumber * AMU_TO_ELECTRON_MASS / HARTREE_TO_CM).sqrt();
        let expected_harmonic =
            IR_INTENSITY_KM_MOL * fundamental_derivative * fundamental_derivative;
        for wavenumber in [0.0, 0.25, 0.5, 1.0, 2.0] {
            let scaled = dipole_moment * transition_derivative_scale(wavenumber).unwrap();
            let actual = IR_INTENSITY_KM_MOL * scaled * scaled;
            let expected = expected_harmonic * wavenumber / harmonic_wavenumber;
            assert!(
                (actual - expected).abs() < 1.0e-12,
                "{wavenumber}: {actual} vs {expected}"
            );
        }
        assert!(transition_derivative_scale(-0.5).is_err());
        assert!(transition_derivative_scale(f64::NAN).is_err());
    }
}
