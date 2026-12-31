// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §17 STAB — wavefunction stability analysis.
//!
//! # What this is
//!
//! The electronic Hessian whose lowest eigenvalue decides whether an SCF
//! solution is a MINIMUM (and not merely a stationary point) is the operator
//! the response solver already applies: `D + K̃` in the signed occupation
//! metric of design §2.2, with `D` the orbital-energy difference and `K̃` the
//! self-consistent kernel. [`crate::response::solver::solve`] already ASSUMES
//! that operator is positive definite — [`IndefiniteStrategy::Refuse`] fires
//! when a CG direction measures `⟨p, Ap⟩_g ≤ 0`. This module turns that
//! standing assumption into a measured, reported number by running the block
//! Davidson of [`super::davidson`] on the same operator.
//!
//! [`IndefiniteStrategy::Refuse`]: super::solver::IndefiniteStrategy::Refuse
//!
//! # The operator, and where its factors come from (design §17.2)
//!
//! Every channel is `A x = Δε·x + 𝒦_ch[x]` on the occupied→virtual amplitudes
//! `x_{ai}`, and the normalization is FIXED by the energy rather than chosen:
//! rotate the converged orbitals by `C(θ) = C exp(θ G)` along the amplitude
//! `x` and expand the SCF energy functional. With `d(x) = C_v x C_oᵀ + h.c.`
//! (real symmetric) and `a(x) = C_v x C_oᵀ − h.c.` (real antisymmetric):
//!
//! ```text
//!   E(θ) − E(0) = θ² ⟨x, A x⟩_g + O(θ⁴),      ⟨x, A x⟩_g = f_max · ⟨x, A x⟩
//! ```
//!
//! so the plain (Davidson) eigenvalue `λ` of `A` satisfies
//! `E(θ) + E(−θ) − 2E(0) = 2 f_max λ θ²` for a `Σx² = 1` eigenvector. That
//! identity is the module's falsifier (`stability_matches_the_rotated_energy`)
//! — it pins the SIGN, the CHANNEL and the MAGNITUDE at once, and it is a
//! cross gate per design §15(a), never a production route.
//!
//! Per channel (`G` the rotation generator, `δP` the first-order density):
//!
//! | channel | `G` | `δP` | `𝒦_ch[x]` |
//! |---|---|---|---|
//! | [`StabilityChannel::InternalReal`] | real antisym., spin-free | `2 d(x)` | `[Cᵀ K_Γ[2d] C]_ov` |
//! | [`StabilityChannel::ExternalSpin`] | real antisym., `±` per spin | `(+d, −d)` | `[Cᵀ K_T[d] C]_ov` |
//! | [`StabilityChannel::ExternalComplex`] | imaginary | `2i a(x)` | `2 [Cᵀ K_anti[a] C]_ov` |
//! | [`StabilityChannel::UnrestrictedInternal`] | real antisym., per spin | `(d_α, d_β)` | `[Cᵀ K^σ[d_α, d_β] C]_ov` |
//! | [`StabilityChannel::ExternalGeneralized`] | α ↔ β | `δP^{βα}` | spin and exchange, see [`super::generalized_stability`] |
//!
//! [`StabilityChannel::ExternalComplex`] applies to an unrestricted reference
//! too, where it is one such block per spin with `δP^σ = i a(x_σ)`.
//!
//! `K_Γ` is the production closed-shell kernel
//! (`hessian::cpscf::cpscf_analytic_kernel_apply`), `K_T` and `K^σ` the
//! coupled open-shell kernel (`hessian::cpscf_uhf::ucphf_analytic_kernel_apply`,
//! the triplet being that kernel at `(P/2, P/2)` with `(+δP, −δP)`), and
//! `K_anti` the
//! projected trace-pairing exchange of design §8.2
//! ([`crate::magnetic::antisymmetric_exchange_kernel`]) — the only kernel that
//! survives on an antisymmetric density, every charge/AES/D4/VSH/spin channel
//! annihilating it through the symmetrized Mulliken convention.
//!
//! [`StabilityChannel::InternalReal`] does not re-derive its operator: it is
//! applied by [`super::solver::operator_apply`] on
//! [`super::solver::ResponseSystem::molecular_restricted`], i.e. it IS the CG
//! operator, byte for byte. [`StabilityChannel::UnrestrictedInternal`] rides
//! the same route on the open-shell system. That is what makes design §17.4's
//! "agreement with the operator the solver already uses" a structural fact
//! rather than a coincidence, and the remaining gates then compare the OTHER
//! route (the spin-adapted TDA kernels of `response::kernel`) against it.
//!
//! # Verdict, resolution, and why `Indefinite` exists
//!
//! A Davidson eigenvalue carries the solver's own error bar, so a verdict of
//! "stable" that would also be returned for an identically-zero spectrum is
//! of no use as a check. [`StabilityVerdict`] therefore has three states and a
//! RESOLUTION: `lowest > resolution` is [`StabilityVerdict::Stable`],
//! `lowest < −resolution` is [`StabilityVerdict::Unstable`], and anything
//! between is [`StabilityVerdict::Indefinite`] — "the sign is not resolvable
//! at this tolerance", which is a diagnosis (a soft or nearly-degenerate
//! reference) and not a pass.
//!
//! # Convergence reporting (design §2.2)
//!
//! A Davidson that did not converge is NOT an error and is NOT silently
//! trusted: the report carries `converged = false`, a
//! [`WARNING_PREFIX`] line naming the residual and the iteration count, and
//! [`StabilityReport::provenance`] returns [`Provenance::Unconverged`]. The
//! combination `converged = false` with [`Provenance::Analytic`] is
//! unrepresentable because the provenance is DERIVED from `converged`.
//!
//! # Scope (design §17.6)
//!
//! Molecular and Γ, every rotation of a collinear determinant into real,
//! complex or spin-mixed orbitals. The periodic `q ≠ 0` channels ride on §3's
//! `K_q` (incommensurate q) and metallic / fractionally occupied references on
//! metallic DFPT — each a TYPED refusal naming its stage, never a silent
//! "stable".

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    OccVirtResponsePropagator, cpscf_analytic_kernel_apply, refuse_smeared_reference,
};
use crate::hessian::cpscf_uhf::{UcphfSystem, ucphf_analytic_kernel_apply};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;

use super::SpinChannel;
use super::davidson::{DavidsonOptions, DavidsonResult, davidson_lowest};
use super::generalized_stability::{
    GeneralizedReference, follow_external_instability, imaginary_curvature, spin_flip_channel,
    unrestricted_complex_channel,
};
use super::kernel::{project_occ_virt, transition_density_from_amplitudes};
use super::perturbation::Provenance;
use super::solver::{Amplitude, Density, ResponseSystem, operator_apply};
use super::tda::OvSpace;

/// The fixed, searchable prefix of every warning this module emits
/// (design §17.3).
pub const WARNING_PREFIX: &str = "WARNING [stability]";

// ---------------------------------------------------------------------------
// Channels
// ---------------------------------------------------------------------------

/// Which stability eigenproblem a report answers (design §17.2).
///
/// A single number without its channel is the same class of error as a charge
/// hardness shipped under a spin label: a singlet (orbital) and a triplet
/// (spin) instability are different objects with different remedies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StabilityChannel {
    /// RHF → RHF internal, real: the singlet `A + B` block. A negative
    /// eigenvalue means the SCF converged onto a saddle WITHIN the space it
    /// was optimized in.
    InternalReal,
    /// RHF → UHF external, spin: the triplet `A + B` block. A negative
    /// eigenvalue means a lower-energy broken-symmetry UHF solution exists —
    /// the channel a stretched bond, a diradical or an antiferromagnetically
    /// coupled pair produces.
    ExternalSpin,
    /// Real → complex orbitals within the reference's spin symmetry (RHF →
    /// complex RHF, UHF → complex UHF): the `A − B` block, the anti-Hermitian
    /// sector of design §8.2 where only exchange acts.
    ExternalComplex,
    /// UHF → UHF internal: the per-spin blocks of the open-shell Hessian.
    UnrestrictedInternal,
    /// UHF → GHF external: rotations between the α and β orbitals, with the
    /// uniform spin rotation removed
    /// ([`super::generalized_stability`]).
    ExternalGeneralized,
}

impl StabilityChannel {
    /// A short human-readable label (used in every warning and error).
    pub fn label(self) -> &'static str {
        match self {
            Self::InternalReal => "internal real (RHF → RHF, singlet A+B)",
            Self::ExternalSpin => "external spin (RHF → UHF, triplet A+B)",
            Self::ExternalComplex => "external complex (real → complex orbitals, A−B)",
            Self::UnrestrictedInternal => "internal (UHF → UHF, per-spin)",
            Self::ExternalGeneralized => "external generalized (UHF → GHF, spin flip)",
        }
    }

    /// The stable identifier the CLI, Python and the §11c registry use.
    ///
    /// The library owns these strings so the three surfaces cannot invent
    /// their own spelling of a channel — a stability number under the wrong
    /// channel name is the failure this whole type exists to prevent.
    pub fn id(self) -> &'static str {
        match self {
            Self::InternalReal => "internal-real",
            Self::ExternalSpin => "external-spin",
            Self::ExternalComplex => "external-complex",
            Self::UnrestrictedInternal => "unrestricted-internal",
            Self::ExternalGeneralized => "external-generalized",
        }
    }

    /// Every identifier, in the order a surface should list them.
    pub fn all() -> [Self; 5] {
        [
            Self::InternalReal,
            Self::ExternalSpin,
            Self::ExternalComplex,
            Self::UnrestrictedInternal,
            Self::ExternalGeneralized,
        ]
    }

    /// Parse an [`Self::id`]; a typed refusal naming every accepted value.
    pub fn from_id(id: &str) -> Result<Self> {
        Self::all()
            .into_iter()
            .find(|channel| channel.id() == id)
            .ok_or_else(|| {
                let accepted: Vec<&str> = Self::all().iter().map(|c| c.id()).collect();
                GxtbError::InvalidInput(format!(
                    "unknown stability channel '{id}'; accepted: {}",
                    accepted.join(", ")
                ))
            })
    }

    /// Whether the channel measures SPIN polarization (the RKS → UKS
    /// instability of design §17.3, which carries a mandatory warning).
    pub fn is_spin_channel(self) -> bool {
        matches!(self, Self::ExternalSpin | Self::ExternalGeneralized)
    }

    /// Whether the channel stays inside the reference's own class (RHF → RHF,
    /// UHF → UHF): the orbital Hessian of the coupled-perturbed equations the
    /// response properties of THIS reference solve. [`stabilize`] follows
    /// these channels. An external channel (RHF → UHF, real → complex, UHF →
    /// GHF) leaves the reference class the caller chose, so it is reported and
    /// only followed when [`StabilizeOptions::follow_external`] asks for it.
    pub fn is_internal(self) -> bool {
        matches!(self, Self::InternalReal | Self::UnrestrictedInternal)
    }

    /// The channels of a RESTRICTED reference that this stage computes.
    pub fn restricted_channels() -> [Self; 3] {
        [
            Self::InternalReal,
            Self::ExternalSpin,
            Self::ExternalComplex,
        ]
    }

    /// The channels of an UNRESTRICTED reference that this stage computes.
    pub fn unrestricted_channels() -> [Self; 3] {
        [
            Self::UnrestrictedInternal,
            Self::ExternalComplex,
            Self::ExternalGeneralized,
        ]
    }

    /// What to do about an instability in this channel (the ACTION half of
    /// design §17.3's three-part warning).
    fn action(self) -> &'static str {
        match self {
            Self::InternalReal => {
                "re-converge the SCF from a rotated guess (follow the eigenvector); the present \
                 solution is a saddle of the restricted energy itself"
            }
            Self::ExternalSpin => {
                "re-run UNRESTRICTED — a lower-energy broken-symmetry (UHF/UKS) solution exists"
            }
            Self::ExternalComplex => {
                "the real constraint is what holds this solution up; a complex (current-carrying) \
                 solution is lower. Follow it with follow_external (--stab-follow-external)"
            }
            Self::UnrestrictedInternal => {
                "re-converge the unrestricted SCF from a rotated guess; the present solution is a \
                 saddle of the open-shell energy"
            }
            Self::ExternalGeneralized => {
                "a noncollinear solution is lower. Follow it with follow_external \
                 (--stab-follow-external), or start the spinor SCF (--gks) from tilted spins"
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

/// The verdict of one channel (design §17.3).
///
/// Three states, not two: `Indefinite` is the honest answer when the lowest
/// eigenvalue is inside the Davidson's own resolution, and a near-zero
/// eigenvalue IS the diagnosis in a soft or nearly-degenerate system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StabilityVerdict {
    /// `lowest > resolution`: the reference is a minimum in this channel.
    Stable,
    /// `lowest < −resolution`: the reference is a saddle in this channel.
    Unstable {
        /// The negative eigenvalue (Eh).
        lowest: f64,
    },
    /// `|lowest| ≤ resolution`: the sign is not resolvable at this tolerance.
    Indefinite {
        /// The measured eigenvalue (Eh) and the resolution it failed to clear.
        lowest: f64,
        /// The resolution threshold used.
        resolution: f64,
    },
}

impl StabilityVerdict {
    /// The stable identifier the three surfaces report.
    pub fn id(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Unstable { .. } => "unstable",
            Self::Indefinite { .. } => "indefinite",
        }
    }

    /// `true` only for [`Self::Unstable`] — an `Indefinite` verdict is NOT an
    /// instability and must not be reported as one.
    pub fn is_unstable(self) -> bool {
        matches!(self, Self::Unstable { .. })
    }

    /// `true` only for [`Self::Stable`]; an `Indefinite` verdict is not a pass.
    pub fn is_stable(self) -> bool {
        matches!(self, Self::Stable)
    }
}

/// One single-orbital component of a stability eigenvector.
#[derive(Clone, Debug, PartialEq)]
pub struct StabilityExcitation {
    /// Occupied MO index (0-based, energy ordered within its spin channel).
    pub from: usize,
    /// Virtual MO index (0-based, global).
    pub to: usize,
    /// Component of the (unit-normalized) eigenvector.
    pub amplitude: f64,
    /// Spin of `from`. The virtual orbital `to` has the same spin, except in
    /// [`StabilityChannel::ExternalGeneralized`], where it has the other one.
    pub channel: SpinChannel,
}

impl StabilityExcitation {
    /// `α MO 4 → 5 (+0.982)`, with the spin of the target when it differs.
    fn describe(&self, channel: StabilityChannel) -> String {
        let flips = channel == StabilityChannel::ExternalGeneralized;
        let (from, to) = match self.channel {
            SpinChannel::Restricted => ("MO", ""),
            SpinChannel::Alpha => ("α MO", if flips { "β MO " } else { "" }),
            SpinChannel::Beta => ("β MO", if flips { "α MO " } else { "" }),
        };
        format!("{from} {} → {to}{} ({:+.3})", self.from, self.to, self.amplitude)
    }
}

/// The stability analysis of ONE channel (design §17.3).
#[derive(Clone, Debug)]
pub struct StabilityReport {
    /// Which eigenproblem this answers.
    pub channel: StabilityChannel,
    /// The lowest few eigenvalues (Eh), ascending. Not just the smallest: a
    /// near-zero eigenvalue is itself the diagnosis.
    pub eigenvalues: Vec<f64>,
    /// `eigenvalues[0]`.
    pub lowest: f64,
    /// The matching eigenvector, `Σ x² = 1`, in the flat occ→virt layout
    /// `k = i_pos·n_virt + a_pos` (α block then β block when unrestricted).
    pub eigenvector: Vec<f64>,
    /// The leading single-orbital components of `eigenvector`
    /// (`|amplitude| ≥ 0.1`, largest first, at most six).
    pub dominant: Vec<StabilityExcitation>,
    /// Stable / unstable / not resolvable.
    pub verdict: StabilityVerdict,
    /// Resolution the verdict was taken at (Eh).
    pub resolution: f64,
    /// Whether the Davidson converged. `false` is a RETURNED, warned result.
    pub converged: bool,
    /// Davidson macro-iterations.
    pub iterations: usize,
    /// Largest per-root residual 2-norm at exit.
    pub max_residual: f64,
    /// Operator applications (the cost metric).
    pub matvec_count: usize,
    /// Norm of the operator applied to the normalized uniform spin rotation
    /// (Eh), in [`StabilityChannel::ExternalGeneralized`] of a polarized
    /// reference. The rotation costs no energy and is removed from the
    /// spectrum, so this measures how stationary the reference is. `None`
    /// where there is no such rotation.
    pub rotation_residual: Option<f64>,
    /// Occupied / virtual counts of the α (or restricted) block.
    pub n_occupied: usize,
    /// See [`Self::n_occupied`].
    pub n_virtual: usize,
    /// `WARNING [stability]` (and Davidson convergence) lines. Empty only
    /// when the channel is stable AND converged.
    pub warnings: Vec<String>,
}

impl StabilityReport {
    /// [`Provenance::Analytic`] when the Davidson converged,
    /// [`Provenance::Unconverged`] with its residual and iteration count
    /// otherwise (design §2.2). Derived, so `converged = false` with
    /// `Provenance::Analytic` is unrepresentable.
    pub fn provenance(&self) -> Provenance {
        Provenance::from_convergence(self.converged, self.max_residual, self.iterations)
    }

    /// Record that the Rayleigh-quotient descent overturned the Davidson's
    /// root (the Davidson had converged an eigenvalue that was not the
    /// minimum). The report already carries the corrected value and
    /// `converged = false`; this adds the warning that says WHY.
    pub(super) fn with_overturned(mut self, overturned: Option<f64>) -> Self {
        if let Some(previous) = overturned {
            self.warnings.push(format!(
                "{WARNING_PREFIX} {}: the block Davidson converged a root at {previous:.6e} Eh \
                 that is NOT the lowest — an independent Rayleigh-quotient descent reached \
                 {:.6e} Eh. A Davidson Ritz value is only an upper bound, so the reported \
                 eigenvalue is the descent's and the report carries converged = false; re-run \
                 with a larger `n_roots` / `max_subspace` for a converged number",
                self.channel.label(),
                self.lowest
            ));
        }
        self
    }

    /// Attach a channel-specific note produced before the eigensolve.
    pub(super) fn with_note(mut self, note: Option<String>) -> Self {
        if let Some(note) = note {
            self.warnings.push(note);
        }
        self
    }

    /// A one-line human summary: channel, eigenvalue, verdict, dominant
    /// component. This is the "not a bare boolean" of design §17.3.
    pub fn summary(&self) -> String {
        let verdict = match self.verdict {
            StabilityVerdict::Stable => "STABLE".to_string(),
            StabilityVerdict::Unstable { .. } => "UNSTABLE".to_string(),
            StabilityVerdict::Indefinite { resolution, .. } => {
                format!("INDEFINITE (|λ| ≤ {resolution:.1e})")
            }
        };
        let dominant = match self.dominant.first() {
            Some(entry) => format!(", dominant {}", entry.describe(self.channel)),
            None => String::new(),
        };
        format!(
            "{}: λ_min = {:+.6e} Eh — {verdict}{dominant}",
            self.channel.label(),
            self.lowest
        )
    }
}

/// The stability analysis of every requested channel.
#[derive(Clone, Debug)]
pub struct StabilityAnalysis {
    /// One report per channel, in the order they were requested.
    pub reports: Vec<StabilityReport>,
    /// `true` when the reference is stable in EVERY channel that was run.
    /// An `Indefinite` channel makes this `false` — an unresolvable sign is
    /// not a pass.
    pub stable: bool,
    /// Conjunction of the per-channel `converged`.
    pub converged: bool,
    /// Concatenation of the per-channel warnings (nothing is dropped).
    pub warnings: Vec<String>,
    /// Whether the reference was unrestricted.
    pub unrestricted: bool,
}

impl StabilityAnalysis {
    /// The smallest eigenvalue over every channel, with its channel.
    pub fn lowest(&self) -> Option<(StabilityChannel, f64)> {
        self.reports
            .iter()
            .map(|report| (report.channel, report.lowest))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    }

    /// The channels whose verdict is [`StabilityVerdict::Unstable`].
    pub fn unstable_channels(&self) -> Vec<StabilityChannel> {
        self.reports
            .iter()
            .filter(|report| report.verdict.is_unstable())
            .map(|report| report.channel)
            .collect()
    }

    /// [`Provenance::Analytic`] only when every channel converged.
    pub fn provenance(&self) -> Provenance {
        let residual = self
            .reports
            .iter()
            .map(|report| report.max_residual)
            .fold(0.0_f64, f64::max);
        let iterations = self
            .reports
            .iter()
            .map(|report| report.iterations)
            .max()
            .unwrap_or(0);
        Provenance::from_convergence(self.converged, residual, iterations)
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// User-facing controls of a stability analysis.
#[derive(Clone, Debug)]
pub struct StabilityOptions {
    /// How many of the lowest eigenvalues to converge per channel
    /// (design §17.3 asks for "the lowest few", not only the smallest).
    pub n_roots: usize,
    /// Davidson residual threshold per root.
    pub tolerance: f64,
    /// Davidson iteration cap.
    pub max_iterations: usize,
    /// Subspace size that triggers a collapse.
    pub max_subspace: usize,
    /// Degeneracy buffer on the tracked Ritz block.
    pub block_buffer: usize,
    /// Verdict resolution (Eh). `None` derives it from `tolerance` as
    /// `10 · tolerance`, which is the scale below which the Davidson cannot
    /// be asked to name a sign.
    pub resolution: Option<f64>,
    /// Which channels to run. Empty means "every channel this stage computes
    /// for the reference's spin layout".
    pub channels: Vec<StabilityChannel>,
    /// Run the independent Rayleigh-quotient descent that checks the Davidson
    /// did not MISS the lowest root (see [`descend_rayleigh_quotient`]).
    ///
    /// On by default and it should stay on: a Davidson Ritz value is an UPPER
    /// bound, so "root 0 converged" is not "root 0 is the minimum", and a
    /// missed root turns an unstable reference into a clean-looking `Stable`
    /// — the one failure mode this whole analysis exists to prevent. It was
    /// not hypothetical: with `n_roots = 1` the water triplet channel
    /// converged `+6.487e-1 Eh` while the true lowest is `+6.417e-1 Eh`
    ///, which is why the guess block is now
    /// random-augmented and why this check exists.
    pub verify_lowest: bool,
    /// Descent iterations per probe when `verify_lowest` is set.
    pub verify_steps: usize,
}

impl Default for StabilityOptions {
    fn default() -> Self {
        Self {
            n_roots: 3,
            tolerance: 1.0e-7,
            max_iterations: 200,
            max_subspace: 60,
            block_buffer: 3,
            resolution: None,
            channels: Vec::new(),
            verify_lowest: true,
            verify_steps: 24,
        }
    }
}

impl StabilityOptions {
    /// The resolution the verdict is taken at.
    pub fn resolved_resolution(&self) -> f64 {
        self.resolution.unwrap_or(10.0 * self.tolerance)
    }

    fn validate(&self) -> Result<()> {
        if self.n_roots == 0 {
            return Err(GxtbError::InvalidInput(
                "stability: n_roots must be at least 1".to_string(),
            ));
        }
        if !(self.tolerance > 0.0) || !self.tolerance.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "stability: tolerance must be finite and positive, got {}",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(GxtbError::InvalidInput(
                "stability: max_iterations must be at least 1".to_string(),
            ));
        }
        let resolution = self.resolved_resolution();
        if !(resolution > 0.0) || !resolution.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "stability: resolution must be finite and positive, got {resolution}"
            )));
        }
        if resolution < self.tolerance {
            return Err(GxtbError::InvalidInput(format!(
                "stability: resolution {resolution:.3e} is below the Davidson tolerance {:.3e}; \
                 a verdict taken inside the solver's own error bar is not a measurement",
                self.tolerance
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Run an SCF and analyse the stability of the converged reference.
pub fn stability(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    scf_options: &GeneratedScfOptions,
    options: &StabilityOptions,
) -> Result<StabilityAnalysis> {
    let mut generated_options = crate::nn::path::fitted(scf_options, molecule)?;
    generated_options.include_derivative_buffers = false;
    let mut generated = calculator.generate_scf_state(molecule, generated_options.clone())?;
    stability_from_state(&mut generated, &generated_options, options)
}

/// Analyse the stability of an already-converged reference (design §17).
pub fn stability_from_state(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    options: &StabilityOptions,
) -> Result<StabilityAnalysis> {
    options.validate()?;
    let unrestricted = generated.electronic_state.alpha_density.is_some();
    let requested: Vec<StabilityChannel> = if options.channels.is_empty() {
        if unrestricted {
            StabilityChannel::unrestricted_channels().to_vec()
        } else {
            StabilityChannel::restricted_channels().to_vec()
        }
    } else {
        options.channels.clone()
    };
    let mut reports = Vec::with_capacity(requested.len());
    for channel in requested {
        reports.push(stability_channel(generated, scf_options, channel, options)?);
    }
    let stable = reports.iter().all(|report| report.verdict.is_stable());
    let converged = reports.iter().all(|report| report.converged);
    let warnings: Vec<String> = reports
        .iter()
        .flat_map(|report| report.warnings.iter().cloned())
        .collect();
    Ok(StabilityAnalysis {
        reports,
        stable,
        converged,
        warnings,
        unrestricted,
    })
}

/// One channel of the analysis (design §17.2).
pub fn stability_channel(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    channel: StabilityChannel,
    options: &StabilityOptions,
) -> Result<StabilityReport> {
    options.validate()?;
    // The Davidson space is spanned by AUFBAU occupied→virtual pairs, so a
    // smeared reference would diagonalize the wrong occupation structure —
    // and "the lowest eigenvalue of an indefinite operator" needs the
    // occupation response before it means anything (design §17.6).
    refuse_smeared_reference(
        &generated.electronic_state,
        &format!("the stability analysis ({})", channel.label()),
    )?;
    let unrestricted = generated.electronic_state.alpha_density.is_some();
    match (channel, unrestricted) {
        (StabilityChannel::UnrestrictedInternal, false) => {
            Err(GxtbError::InvalidInput(format!(
                "the stability analysis ({}) needs an UNRESTRICTED reference, but this state is \
                 closed shell. Use {:?} / {:?} / {:?} instead — on a restricted reference the \
                 spin channel is exactly the RHF → UHF question",
                channel.label(),
                StabilityChannel::InternalReal,
                StabilityChannel::ExternalSpin,
                StabilityChannel::ExternalComplex,
            )))
        }
        (StabilityChannel::ExternalGeneralized, false) => {
            Err(GxtbError::InvalidInput(format!(
                "the stability analysis ({}) needs an UNRESTRICTED reference, but this state is \
                 closed shell. Its spin-flip rotations are exactly those of {:?} and {:?}, so \
                 request these two",
                channel.label(),
                StabilityChannel::ExternalSpin,
                StabilityChannel::ExternalComplex,
            )))
        }
        (StabilityChannel::InternalReal | StabilityChannel::ExternalSpin, true) => {
            Err(GxtbError::InvalidInput(format!(
                "the stability analysis ({}) is defined at a RESTRICTED reference, but this \
                 state is unrestricted. Use {:?}, {:?} and {:?} for an open-shell reference",
                channel.label(),
                StabilityChannel::UnrestrictedInternal,
                StabilityChannel::ExternalComplex,
                StabilityChannel::ExternalGeneralized,
            )))
        }
        (StabilityChannel::UnrestrictedInternal, true) => {
            unrestricted_internal_channel(generated, scf_options, options)
        }
        (StabilityChannel::ExternalComplex, true) => {
            unrestricted_complex_channel(generated, options)
        }
        (StabilityChannel::ExternalGeneralized, true) => spin_flip_channel(generated, options),
        (
            StabilityChannel::InternalReal
            | StabilityChannel::ExternalSpin
            | StabilityChannel::ExternalComplex,
            false,
        ) => restricted_channel(generated, scf_options, channel, options),
    }
}

// ---------------------------------------------------------------------------
// Following an instability into its basin (design §17.3, the ACTION half)
// ---------------------------------------------------------------------------

/// One followed descent step of [`stabilize`].
#[derive(Clone, Debug)]
pub struct DescentStep {
    /// The channel whose eigenvector was followed.
    pub channel: StabilityChannel,
    /// The eigenvalue that was followed (Eh, negative).
    pub eigenvalue: f64,
    /// The rotation angle taken (radians; sign as attempted).
    pub theta: f64,
    /// Electronic energy before the step (Eh).
    pub energy_before: f64,
    /// Electronic energy after re-convergence (Eh).
    pub energy_after: f64,
}

/// Controls of [`stabilize`] — everything [`StabilityOptions`] has, plus the
/// descent. Following is OPT-IN: [`stability`] never descends, and every
/// surface leaves it off by default.
#[derive(Clone, Debug)]
pub struct StabilizeOptions {
    /// The analysis run before every descent attempt.
    pub analysis: StabilityOptions,
    /// Maximum descent attempts (default 3).
    pub max_descents: usize,
    /// Orbital-rotation angle per attempt (radians, default 0.3).
    pub step_angle: f64,
    /// Required electronic-energy drop per accepted step (Eh, default 1e-8).
    pub min_energy_drop: f64,
    /// Follow the lowest external instability of the internally stable
    /// reference into the spinor SCF (default off). The solution is returned
    /// in [`StabilizeReport::generalized`] beside the collinear reference.
    pub follow_external: bool,
}

impl Default for StabilizeOptions {
    fn default() -> Self {
        Self {
            analysis: StabilityOptions::default(),
            max_descents: 3,
            step_angle: 0.3,
            min_energy_drop: 1.0e-8,
            follow_external: false,
        }
    }
}

/// The outcome of [`stabilize`].
#[derive(Clone, Debug)]
pub struct StabilizeReport {
    /// The analysis of the input reference.
    pub initial: StabilityAnalysis,
    /// Every accepted descent step (empty when the input was already stable).
    pub descents: Vec<DescentStep>,
    /// The analysis of the final reference.
    pub final_analysis: StabilityAnalysis,
    /// The spinor solution below the final reference, when
    /// [`StabilizeOptions::follow_external`] found an external instability to
    /// follow.
    pub generalized: Option<GeneralizedReference>,
    /// Whether the final collinear reference is stable in every computed
    /// channel. Following an external instability does not change that
    /// reference, so it stays `false` then.
    pub stabilized: bool,
    /// Whether every analysis along the way converged.
    pub converged: bool,
    /// Every `WARNING [stability]` line along the way.
    pub warnings: Vec<String>,
}

/// Follow instabilities into their basins: analyse, rotate the occupied
/// orbitals along the lowest unstable eigenvector
/// ([`rotated_occupied_coefficients`]), re-converge the SCF from the rotated
/// density, and repeat until stable or out of descents.
///
/// Each accepted step MUST lower the electronic energy by at least
/// `min_energy_drop` (both signs of `theta` are tried); a step that does not
/// is not a descent and the loop stops rather than wandering. The returned
/// state is the final reference — callers (e.g. a TD run on a stabilized
/// reference) continue from it.
///
/// The descents use the INTERNAL channels only — restricted internal (RHF →
/// RHF) and unrestricted internal (UHF → UHF), the stability of the
/// coupled-perturbed equations of the reference class the caller chose. The
/// class of the returned state is never changed: an external instability (RHF
/// → UHF triplet, real → complex, UHF → GHF) is analysed and reported with a
/// warning that says how to choose the other class explicitly.
///
/// With [`StabilizeOptions::follow_external`] the lowest external instability
/// of the final, internally stable reference is also followed, once, into the
/// spinor SCF ([`follow_external_instability`]). That solution stands beside
/// the returned collinear state and its own stability is not analysed.
///
/// # Errors
///
/// Invalid options; an SCF that does not converge; a descent attempted on an
/// unconverged channel report (the eigenvector is not trustworthy).
pub fn stabilize(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    scf_options: &GeneratedScfOptions,
    options: &StabilizeOptions,
) -> Result<(StabilizeReport, GeneratedScfState)> {
    if options.max_descents == 0 {
        return Err(GxtbError::InvalidInput(
            "stabilize: max_descents must be at least 1".to_string(),
        ));
    }
    if !(options.step_angle > 0.0) || !options.step_angle.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "stabilize: step_angle must be finite and positive, got {}",
            options.step_angle
        )));
    }
    let mut scf_opts = crate::nn::path::fitted(scf_options, molecule)?;
    scf_opts.include_derivative_buffers = false;
    let mut generated = calculator.generate_scf_state(molecule, scf_opts.clone())?;
    let initial = stability_from_state(&mut generated, &scf_opts, &options.analysis)?;
    let mut warnings = initial.warnings.clone();
    let mut converged = initial.converged;
    let mut descents = Vec::new();
    let mut analysis = initial.clone();
    for _ in 0..options.max_descents {
        let Some(report) = analysis
            .reports
            .iter()
            .filter(|r| r.verdict.is_unstable() && r.channel.is_internal())
            .min_by(|a, b| a.lowest.partial_cmp(&b.lowest).expect("finite eigenvalues"))
        else {
            break;
        };
        if !report.converged {
            warnings.push(format!(
                "{} not descending on the unconverged {} channel: the eigenvector is not \
                 trustworthy (residual {:.3e})",
                WARNING_PREFIX,
                report.channel.label(),
                report.max_residual
            ));
            break;
        }
        let energy_before = electronic_energy(&generated)?;
        let mut accepted: Option<(GeneratedScfState, f64, f64)> = None;
        for sign in [1.0, -1.0] {
            let theta = sign * options.step_angle;
            let candidate =
                descend_once(calculator, molecule, &scf_opts, &generated, report, theta)?;
            let energy_after = electronic_energy(&candidate)?;
            if energy_before - energy_after >= options.min_energy_drop {
                accepted = Some((candidate, energy_after, theta));
                break;
            }
        }
        let Some((candidate, energy_after, theta)) = accepted else {
            warnings.push(format!(
                "{} the {} instability (λ = {:.6e} Eh) does not descend: neither rotation sign \
                 lowers the energy by {:.1e} Eh; stopping rather than wandering",
                WARNING_PREFIX,
                report.channel.label(),
                report.lowest,
                options.min_energy_drop
            ));
            break;
        };
        descents.push(DescentStep {
            channel: report.channel,
            eigenvalue: report.lowest,
            theta,
            energy_before,
            energy_after,
        });
        generated = candidate;
        analysis = stability_from_state(&mut generated, &scf_opts, &options.analysis)?;
        converged &= analysis.converged;
        warnings.extend(analysis.warnings.iter().cloned());
    }
    let internal_unstable = analysis
        .reports
        .iter()
        .any(|r| r.verdict.is_unstable() && r.channel.is_internal());
    let mut generalized = None;
    if options.follow_external {
        let lowest = analysis
            .reports
            .iter()
            .filter(|r| r.verdict.is_unstable() && !r.channel.is_internal() && r.converged)
            .min_by(|a, b| a.lowest.total_cmp(&b.lowest));
        if internal_unstable {
            warnings.push(format!(
                "{WARNING_PREFIX} the reference is still unstable within its own class, so no \
                 external instability is followed"
            ));
        } else if let Some(report) = lowest {
            let solution = follow_external_instability(
                &mut generated,
                &scf_opts,
                report,
                options.step_angle,
            )?;
            if !solution.converged {
                warnings.push(format!(
                    "{WARNING_PREFIX} following the {} instability: the spinor SCF {} \
                     (E − E_ref = {:.6e} Eh after {} cycles)",
                    report.channel.label(),
                    if solution.spinor.converged {
                        "converged, but not below the reference"
                    } else {
                        "did not converge"
                    },
                    solution.energy_change(),
                    solution.spinor.cycles
                ));
            }
            warnings.extend(solution.spinor.warnings.iter().cloned());
            converged &= solution.converged;
            generalized = Some(solution);
        }
    }
    if descents.len() == options.max_descents && internal_unstable {
        warnings.push(format!(
            "{} stopped at the descent cap ({} descents) with the reference still unstable; \
             raise max_descents (--stab-max-descents) to follow further",
            WARNING_PREFIX, options.max_descents
        ));
    }
    for report in analysis.reports.iter().filter(|r| {
        r.verdict.is_unstable()
            && !r.channel.is_internal()
            && generalized
                .as_ref()
                .is_none_or(|solution: &GeneralizedReference| solution.channel != r.channel)
    }) {
        warnings.push(format!(
            "{} the {} instability (λ = {:.6e} Eh) is reported, NOT followed: stabilize \
             keeps the reference class that was requested. Leaving that class is an explicit \
             choice: {}",
            WARNING_PREFIX,
            report.channel.label(),
            report.lowest,
            report.channel.action()
        ));
    }
    let stabilized = analysis.stable;
    Ok((
        StabilizeReport {
            initial,
            descents,
            final_analysis: analysis,
            generalized,
            stabilized,
            converged,
            warnings,
        },
        generated,
    ))
}

/// The electronic energy of a converged state (nuclear repulsion is geometry
/// constant, so differences of this are total-energy differences).
/// The SCF options that re-converge onto the reference [`stabilize`] ended
/// on: `scf_options` with the stabilized densities as the warm start
/// (`initial_spin_density` for an unrestricted reference, `initial_density`
/// otherwise). The reference class is the one `scf_options` requested —
/// [`stabilize`] follows internal channels only — and nothing here changes
/// it. Every property computed with these options runs on the stabilized
/// reference — the purpose of following an instability at all. `None` when
/// no descent was taken (the input reference is the one to use).
///
/// # Errors
/// A stabilized state without its density, or one whose reference class
/// differs from the requested one.
pub fn options_for_stabilized_reference(
    molecule: &crate::molecule::Molecule,
    scf_options: &GeneratedScfOptions,
    report: &StabilizeReport,
    stabilized: &GeneratedScfState,
) -> Result<Option<GeneratedScfOptions>> {
    if report.descents.is_empty() {
        return Ok(None);
    }
    let requested = scf_options.reference_class_for(molecule);
    if stabilized.reference_class() != requested {
        return Err(GxtbError::InvalidInput(format!(
            "stabilize: the stabilized reference is {} but {} was requested; the descent \
             must never change the reference class",
            stabilized.reference_class().label(),
            requested.label()
        )));
    }
    let mut options = scf_options.clone();
    let state = &stabilized.electronic_state;
    match (&state.alpha_density, &state.beta_density) {
        (Some(alpha), Some(beta)) => {
            options.initial_spin_density = Some((alpha.clone(), beta.clone()));
            options.initial_density = None;
        }
        _ => {
            let density = state.density.clone().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "stabilize: the stabilized state carries no density".to_string(),
                )
            })?;
            options.initial_density = Some(density);
            options.initial_spin_density = None;
        }
    }
    Ok(Some(options))
}

/// The electronic energy of a converged reference, restricted or
/// unrestricted — what [`stabilize`] compares across a descent, and what a
/// re-converged reference is checked against.
///
/// # Errors
/// None at present (kept fallible like the state accessors it reads).
pub fn reference_electronic_energy(generated: &GeneratedScfState) -> Result<f64> {
    electronic_energy(generated)
}

fn electronic_energy(generated: &GeneratedScfState) -> Result<f64> {
    if let Some(unrestricted) = generated.unrestricted_scf.as_ref() {
        Ok(unrestricted.energy_electronic)
    } else {
        Ok(generated.scf.energy_electronic)
    }
}

/// A deterministic pseudo-random unit generator in the occupied-virtual block
/// of `propagator` (entries `(a, i)`), from the sequence `state`.
fn scrambled_generator(propagator: &OccVirtResponsePropagator, state: &mut u64) -> Matrix {
    let norb = propagator.num_orbitals();
    let mut x = Matrix::zeros(norb, norb);
    let mut sum = 0.0;
    for &i in &propagator.occupied_indices() {
        for &a in &propagator.virtual_indices() {
            // xorshift64*: reproducible and independent of the platform.
            *state ^= *state >> 12;
            *state ^= *state << 25;
            *state ^= *state >> 27;
            let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
            let value = bits as f64 / (1u64 << 53) as f64 - 0.5;
            x[(a, i)] = value;
            sum += value * value;
        }
    }
    if sum > 0.0 {
        x = x.scaled(1.0 / sum.sqrt());
    }
    x
}

/// Turn the occupied orbitals of `generated` by `theta` along a fixed
/// pseudo-random direction of the occupied-virtual rotations (one per spin
/// channel) and re-converge. A saddle in the orbital rotations has a
/// direction of negative curvature that a generic direction overlaps, so a
/// direct minimiser started there goes down to a lower stationary point; a
/// minimum returns to itself. One SCF, where the lowest eigenvalue of the
/// electronic Hessian takes a Davidson solve.
pub(crate) fn scrambled_restart(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    scf_options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    theta: f64,
    seed: u64,
) -> Result<GeneratedScfState> {
    let mut follow_options = scf_options.clone();
    let mut state = seed | 1;
    if generated.electronic_state.alpha_density.is_some() {
        let (system, _, _) = unrestricted_reference(&generated.electronic_state)?;
        let xa = scrambled_generator(&system.alpha, &mut state);
        let xb = scrambled_generator(&system.beta, &mut state);
        let ra = rotated_occupied_coefficients(&system.alpha, &xa, theta)?;
        let rb = rotated_occupied_coefficients(&system.beta, &xb, theta)?;
        follow_options.initial_spin_density = Some((ra.mul(&ra.transpose())?, rb.mul(&rb.transpose())?));
        follow_options.initial_density = None;
    } else {
        let (propagator, _) = restricted_reference(&generated.electronic_state)?;
        let x = scrambled_generator(&propagator, &mut state);
        let rotated = rotated_occupied_coefficients(&propagator, &x, theta)?;
        follow_options.initial_density = Some(rotated.mul(&rotated.transpose())?.scaled(2.0));
        follow_options.initial_spin_density = None;
    }
    calculator.generate_scf_state(molecule, follow_options)
}

/// One descent attempt: rotate along the unstable eigenvector of `report` by
/// `theta` and re-converge. Returns the re-converged state (the caller checks
/// the energy drop).
pub(crate) fn descend_once(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    scf_options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    report: &StabilityReport,
    theta: f64,
) -> Result<GeneratedScfState> {
    let unrestricted = generated.electronic_state.alpha_density.is_some();
    let mut follow_options = scf_options.clone();
    follow_options.include_derivative_buffers = false;
    match report.channel {
        StabilityChannel::InternalReal => {
            if unrestricted {
                return Err(GxtbError::InvalidInput(format!(
                    "stabilize: cannot follow the {} channel on an unrestricted reference",
                    report.channel.label()
                )));
            }
            let (propagator, _) = restricted_reference(&generated.electronic_state)?;
            let space = OvSpace::from_propagator(&propagator);
            let x = space.unflatten(&report.eigenvector, propagator.num_orbitals());
            let rotated = rotated_occupied_coefficients(&propagator, &x, theta)?;
            let mut guess = rotated.mul(&rotated.transpose())?;
            guess = guess.scaled(2.0);
            follow_options.initial_density = Some(guess);
            follow_options.initial_spin_density = None;
        }
        StabilityChannel::UnrestrictedInternal => {
            if !unrestricted {
                return Err(GxtbError::InvalidInput(format!(
                    "stabilize: cannot follow the {} channel on a restricted reference",
                    report.channel.label()
                )));
            }
            let (system, _, _) = unrestricted_reference(&generated.electronic_state)?;
            let (prop_a, prop_b) = (system.alpha, system.beta);
            let space_a = OvSpace::from_propagator(&prop_a);
            let space_b = OvSpace::from_propagator(&prop_b);
            let (flat_a, flat_b) = report.eigenvector.split_at(space_a.dim());
            if flat_b.len() != space_b.dim() {
                return Err(GxtbError::DimensionMismatch {
                    context: "stabilize: UHF instability eigenvector layout".to_string(),
                    expected: (space_a.dim() + space_b.dim()).to_string(),
                    actual: report.eigenvector.len().to_string(),
                });
            }
            let xa = space_a.unflatten(flat_a, prop_a.num_orbitals());
            let xb = space_b.unflatten(flat_b, prop_b.num_orbitals());
            let ra = rotated_occupied_coefficients(&prop_a, &xa, theta)?;
            let rb = rotated_occupied_coefficients(&prop_b, &xb, theta)?;
            let pa = ra.mul(&ra.transpose())?;
            let pb = rb.mul(&rb.transpose())?;
            follow_options.initial_spin_density = Some((pa, pb));
            follow_options.initial_density = None;
        }
        StabilityChannel::ExternalSpin
        | StabilityChannel::ExternalComplex
        | StabilityChannel::ExternalGeneralized => {
            return Err(GxtbError::InvalidInput(format!(
                "stabilize: the {} channel leaves the reference class, so the collinear SCF can \
                 not follow it",
                report.channel.label()
            )));
        }
    }
    calculator.generate_scf_state(molecule, follow_options)
}

// ---------------------------------------------------------------------------
// The restricted channels
// ---------------------------------------------------------------------------

/// The restricted reference's `(propagator, half density)` pair.
pub(super) fn restricted_reference(state: &ElectronicState) -> Result<(OccVirtResponsePropagator, Matrix)> {
    let fock = state
        .fock
        .as_ref()
        .ok_or_else(|| missing("the converged Fock"))?;
    let overlap = state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the AO overlap"))?;
    let density = state
        .density
        .as_ref()
        .ok_or_else(|| missing("the converged density"))?;
    let electrons = state
        .electron_count
        .ok_or_else(|| missing("the electron count"))?;
    if !electrons.is_multiple_of(2) {
        return Err(GxtbError::InvalidInput(format!(
            "the stability analysis: odd electron count {electrons} on the restricted path"
        )));
    }
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
    Ok((propagator, density.scaled(0.5)))
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("the stability analysis requires {what}"))
}

/// `d(x) = C_v x C_oᵀ + C_o xᵀ C_vᵀ` — the SYMMETRIC one-sided embedding.
fn symmetric_embedding(propagator: &OccVirtResponsePropagator, x: &Matrix) -> Result<Matrix> {
    let one_sided = transition_density_from_amplitudes(propagator, x)?;
    let mut d = one_sided.transpose();
    d.add_assign(&one_sided)?;
    Ok(d)
}

/// `a(x) = C_v x C_oᵀ − C_o xᵀ C_vᵀ` — the ANTISYMMETRIC one-sided embedding.
pub(super) fn antisymmetric_embedding(propagator: &OccVirtResponsePropagator, x: &Matrix) -> Result<Matrix> {
    let one_sided = transition_density_from_amplitudes(propagator, x)?;
    let mut a = one_sided.clone();
    a.add_scaled_assign(&one_sided.transpose(), -1.0)?;
    Ok(a)
}

/// The warning for a complex channel without the unified exchange, `None` when
/// the exchange is there.
pub(super) fn missing_exchange_note(generated: &GeneratedScfState) -> Result<Option<String>> {
    let nao = generated.scc_potential.overlap.nrows();
    let mut probe = Matrix::zeros(nao, nao);
    if nao >= 2 {
        probe[(0, 1)] = 1.0;
        probe[(1, 0)] = -1.0;
    }
    let present = crate::magnetic::antisymmetric_exchange_kernel(
        &generated.scc_potential,
        &generated.shell_charges,
        &probe,
    )?
    .is_some();
    Ok((!present).then(|| {
        format!(
            "{WARNING_PREFIX} {}: the unified exchange is absent for this potential, and it is \
             the ONLY kernel that acts on an antisymmetric density — so this channel reduces to \
             the bare orbital-energy gap Δε and carries no self-consistent information. The \
             eigenvalue below is min Δε under another name",
            StabilityChannel::ExternalComplex.label()
        )
    }))
}

fn restricted_channel(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    channel: StabilityChannel,
    options: &StabilityOptions,
) -> Result<StabilityReport> {
    let (propagator, half_density) = restricted_reference(&generated.electronic_state)?;
    let space = OvSpace::from_propagator(&propagator);
    let dim = space.dim();
    if dim == 0 {
        return Err(GxtbError::InvalidInput(format!(
            "the stability analysis ({}): the occupied→virtual space is empty ({} occupied, {} \
             virtual)",
            channel.label(),
            space.occupied.len(),
            space.virtuals.len()
        )));
    }
    let norb = propagator.num_orbitals();
    // The anti-Hermitian sector has EXACTLY ONE kernel — the antisymmetric
    // exchange — because every charge-type channel annihilates an
    // antisymmetric density. If the unified exchange is absent for this
    // potential the channel degenerates to `Δε`, which would be a restatement
    // of the orbital-energy gap reported as a stability verdict. Detect that
    // ONCE, up front, and say so rather than letting the report look like a
    // measurement.
    let note = if channel == StabilityChannel::ExternalComplex {
        missing_exchange_note(generated)?
    } else {
        None
    };
    let (davidson, matvec_count, overturned) = {
        // The INTERNAL REAL channel is applied by the response solver's own
        // `operator_apply` on the very system the CG runs on, so the two
        // routes are one route (design §17.4).
        let system = ResponseSystem::molecular_restricted(&propagator)?;
        let mut sigma = |flat: &[f64]| -> Result<Vec<f64>> {
            let x = space.unflatten(flat, norb);
            let state = &generated.electronic_state;
            match channel {
                StabilityChannel::InternalReal => {
                    let amplitude = Amplitude::from_ov_matrices(&system, &[&x])?;
                    let potential = &mut generated.scc_potential;
                    let mut kernel = |density: &Density<f64>| -> Result<Density<f64>> {
                        let block = density.single()?;
                        Ok(Density::restricted(cpscf_analytic_kernel_apply(
                            state,
                            potential,
                            scf_options,
                            block,
                        )?))
                    };
                    let image = operator_apply(&system, &mut kernel, &amplitude)?;
                    Ok(space.flatten(&image.to_ov_matrices(&system)?[0]))
                }
                StabilityChannel::ExternalSpin => {
                    let d = symmetric_embedding(&propagator, &x)?;
                    let minus = d.scaled(-1.0);
                    let (alpha, _beta) = ucphf_analytic_kernel_apply(
                        state,
                        &mut generated.scc_potential,
                        scf_options,
                        &half_density,
                        &half_density,
                        &d,
                        &minus,
                    )?;
                    let coupling = project_occ_virt(&propagator, &alpha)?;
                    let mut out = space.flatten(&coupling);
                    add_gaps(&mut out, flat, &space);
                    Ok(out)
                }
                StabilityChannel::ExternalComplex => {
                    imaginary_curvature(generated, &propagator, &space, flat)
                }
                other => Err(GxtbError::InvalidInput(format!(
                    "the stability analysis: {} is not a restricted channel",
                    other.label()
                ))),
            }
        };
        solve_channel(dim, &space.gaps, &mut sigma, options)?
    };
    Ok(assemble_report(
        channel,
        davidson,
        matvec_count,
        &[(&space, SpinChannel::Restricted)],
        options,
    )
    .with_overturned(overturned)
    .with_note(note))
}

// ---------------------------------------------------------------------------
// The unrestricted internal channel
// ---------------------------------------------------------------------------

/// The unrestricted reference's `(propagators, P_α, P_β)`.
pub(super) fn unrestricted_reference(
    state: &ElectronicState,
) -> Result<(UcphfSystem, Matrix, Matrix)> {
    let overlap = state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the AO overlap"))?;
    let spin = |fock: &Option<Matrix>, density: &Option<Matrix>, name: &str| {
        let fock = fock
            .as_ref()
            .ok_or_else(|| missing(&format!("the converged {name} Fock")))?;
        let density = density
            .as_ref()
            .ok_or_else(|| missing(&format!("the converged {name} density")))?;
        let electrons = electron_count(density, overlap)?;
        let propagator = OccVirtResponsePropagator::from_converged_spin(fock, overlap, electrons)?;
        Ok::<_, GxtbError>((propagator, density.clone()))
    };
    let (alpha, alpha_density) = spin(&state.alpha_fock, &state.alpha_density, "α")?;
    let (beta, beta_density) = spin(&state.beta_fock, &state.beta_density, "β")?;
    Ok((UcphfSystem { alpha, beta }, alpha_density, beta_density))
}

fn unrestricted_internal_channel(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    options: &StabilityOptions,
) -> Result<StabilityReport> {
    let channel = StabilityChannel::UnrestrictedInternal;
    let (system_uhf, base_alpha, base_beta) = unrestricted_reference(&generated.electronic_state)?;
    let alpha_space = OvSpace::from_propagator(&system_uhf.alpha);
    let beta_space = OvSpace::from_propagator(&system_uhf.beta);
    let dim = alpha_space.dim() + beta_space.dim();
    if dim == 0 {
        return Err(GxtbError::InvalidInput(format!(
            "the stability analysis ({}): the occupied→virtual space is empty",
            channel.label()
        )));
    }
    let mut gaps = alpha_space.gaps.clone();
    gaps.extend_from_slice(&beta_space.gaps);
    let system = ResponseSystem::molecular_unrestricted(&system_uhf)?;
    let norb_alpha = system_uhf.alpha.num_orbitals();
    let norb_beta = system_uhf.beta.num_orbitals();
    let (davidson, matvec_count, overturned) = {
        let mut sigma = |flat: &[f64]| -> Result<Vec<f64>> {
            let (alpha_flat, beta_flat) = flat.split_at(alpha_space.dim());
            let x_alpha = alpha_space.unflatten(alpha_flat, norb_alpha);
            let x_beta = beta_space.unflatten(beta_flat, norb_beta);
            let amplitude = Amplitude::from_ov_matrices(&system, &[&x_alpha, &x_beta])?;
            let state = &generated.electronic_state;
            let potential = &mut generated.scc_potential;
            let mut kernel = |density: &Density<f64>| -> Result<Density<f64>> {
                let (d_alpha, d_beta) = density.pair()?;
                let (k_alpha, k_beta) = ucphf_analytic_kernel_apply(
                    state,
                    potential,
                    scf_options,
                    &base_alpha,
                    &base_beta,
                    d_alpha,
                    d_beta,
                )?;
                Ok(Density::unrestricted(k_alpha, k_beta))
            };
            let image = operator_apply(&system, &mut kernel, &amplitude)?;
            let matrices = image.to_ov_matrices(&system)?;
            let mut out = alpha_space.flatten(&matrices[0]);
            out.extend(beta_space.flatten(&matrices[1]));
            Ok(out)
        };
        solve_channel(dim, &gaps, &mut sigma, options)?
    };
    Ok(assemble_report(
        channel,
        davidson,
        matvec_count,
        &[
            (&alpha_space, SpinChannel::Alpha),
            (&beta_space, SpinChannel::Beta),
        ],
        options,
    )
    .with_overturned(overturned))
}

/// `round(tr(P S))` — the integer electron count of one spin density.
fn electron_count(density: &Matrix, overlap: &Matrix) -> Result<usize> {
    let trace = density.trace_product(overlap)?;
    if !trace.is_finite() || trace < -0.5 {
        return Err(GxtbError::InvalidInput(format!(
            "the stability analysis: tr(P S) = {trace} is not a physical electron count"
        )));
    }
    let rounded = trace.round();
    if (trace - rounded).abs() > 1.0e-6 {
        return Err(GxtbError::InvalidInput(format!(
            "the stability analysis: tr(P S) = {trace:.9} is not an integer; the occ→virt space \
             of a fractionally occupied reference needs the occupation response (design §17.6)"
        )));
    }
    Ok(rounded as usize)
}

// ---------------------------------------------------------------------------
// Davidson driver and report assembly
// ---------------------------------------------------------------------------

pub(super) fn add_gaps(sigma: &mut [f64], flat: &[f64], space: &OvSpace) {
    for (value, (x, gap)) in sigma.iter_mut().zip(flat.iter().zip(space.gaps.iter())) {
        *value += gap * x;
    }
}

/// `sign(Δε − θ) · max(|Δε − θ|, 0.05)` — the clamped Davidson/descent
/// denominator, shared so the two routes precondition identically.
fn clamped_denominator(gap: f64, theta: f64) -> f64 {
    let denom = gap - theta;
    if denom.abs() < 0.05 {
        0.05_f64.copysign(denom)
    } else {
        denom
    }
}

/// A deterministic pseudo-random unit vector (xorshift; no external crate, so
/// the verification is reproducible run to run and machine to machine).
fn probe_vector(dim: usize, seed: u64) -> Vec<f64> {
    let mut state = seed | 1;
    let mut v: Vec<f64> = (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        for value in v.iter_mut() {
            *value /= norm;
        }
    }
    v
}

pub(super) fn plain_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Minimize the Rayleigh quotient `ρ(v) = ⟨v, A v⟩ / ⟨v, v⟩` by locally
/// optimal preconditioned conjugate descent (LOBPCG with the three-term
/// subspace `{v, M⁻¹r, p}`), returning `(ρ, v, matvecs)`.
///
/// This exists as an INDEPENDENT check on the Davidson, not as the production
/// eigensolver: `ρ` decreases monotonically and converges to `λ_min` from
/// above for a start with generic overlap, so if it lands BELOW the Davidson's
/// reported lowest, the Davidson missed a root and said "stable" about an
/// operator that has something lower. A Davidson Ritz value is only an upper
/// bound; this is what makes the verdict a measurement rather than a hope.
pub fn descend_rayleigh_quotient<F>(
    dim: usize,
    gaps: &[f64],
    sigma: &mut F,
    start: Vec<f64>,
    steps: usize,
) -> Result<(f64, Vec<f64>, usize)>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    if dim == 0 || start.len() != dim {
        return Err(GxtbError::DimensionMismatch {
            context: "stability: Rayleigh descent start".to_string(),
            expected: dim.to_string(),
            actual: start.len().to_string(),
        });
    }
    let mut v = start;
    let norm = plain_dot(&v, &v).sqrt();
    if !(norm > 0.0) {
        return Err(GxtbError::InvalidInput(
            "stability: the Rayleigh descent was given a null starting vector".to_string(),
        ));
    }
    for value in v.iter_mut() {
        *value /= norm;
    }
    let mut av = sigma(&v)?;
    let mut matvecs = 1usize;
    let mut rho = plain_dot(&v, &av);
    let mut previous: Option<(Vec<f64>, Vec<f64>)> = None;
    for _ in 0..steps {
        let residual: Vec<f64> = av.iter().zip(v.iter()).map(|(a, x)| a - rho * x).collect();
        if plain_dot(&residual, &residual).sqrt() < 1.0e-12 {
            break;
        }
        let w: Vec<f64> = residual
            .iter()
            .enumerate()
            .map(|(k, value)| value / clamped_denominator(gaps[k], rho))
            .collect();
        let w_norm = plain_dot(&w, &w).sqrt();
        if !(w_norm > 0.0) || !w_norm.is_finite() {
            break;
        }
        let w: Vec<f64> = w.iter().map(|value| value / w_norm).collect();
        let aw = sigma(&w)?;
        matvecs += 1;
        let mut basis: Vec<(&[f64], &[f64])> = vec![(&v, &av), (&w, &aw)];
        if let Some((p, ap)) = previous.as_ref() {
            basis.push((p, ap));
        }
        let m = basis.len();
        let mut h = Matrix::zeros(m, m);
        let mut s = Matrix::zeros(m, m);
        for row in 0..m {
            for col in 0..m {
                h[(row, col)] = plain_dot(basis[row].0, basis[col].1);
                s[(row, col)] = plain_dot(basis[row].0, basis[col].0);
            }
        }
        h.symmetrize();
        s.symmetrize();
        // A near-dependent `p` makes the 3×3 overlap singular; drop it and
        // fall back to the two-term subspace rather than trusting a solve.
        let solution = match crate::scf::generalized_symmetric_eigen(&h, &s) {
            Ok(solution) => solution,
            Err(_) if m == 3 => {
                let mut h2 = Matrix::zeros(2, 2);
                let mut s2 = Matrix::zeros(2, 2);
                for row in 0..2 {
                    for col in 0..2 {
                        h2[(row, col)] = h[(row, col)];
                        s2[(row, col)] = s[(row, col)];
                    }
                }
                basis.truncate(2);
                crate::scf::generalized_symmetric_eigen(&h2, &s2)?
            }
            Err(error) => return Err(error),
        };
        let m = basis.len();
        let coefficients: Vec<f64> = (0..m).map(|row| solution.vectors[(row, 0)]).collect();
        let mut v_new = vec![0.0; dim];
        let mut av_new = vec![0.0; dim];
        let mut p_new = vec![0.0; dim];
        let mut ap_new = vec![0.0; dim];
        for (index, (vector, image)) in basis.iter().enumerate() {
            let c = coefficients[index];
            for k in 0..dim {
                v_new[k] += c * vector[k];
                av_new[k] += c * image[k];
                if index > 0 {
                    p_new[k] += c * vector[k];
                    ap_new[k] += c * image[k];
                }
            }
        }
        let norm = plain_dot(&v_new, &v_new).sqrt();
        if !(norm > 0.0) || !norm.is_finite() {
            break;
        }
        for k in 0..dim {
            v_new[k] /= norm;
            av_new[k] /= norm;
        }
        let candidate = plain_dot(&v_new, &av_new);
        if !candidate.is_finite() || candidate > rho {
            // The Rayleigh quotient is monotone by construction; a rise means
            // the small solve was numerically degenerate. Stop with what we
            // have rather than walking uphill.
            break;
        }
        rho = candidate;
        v = v_new;
        av = av_new;
        previous = Some((p_new, ap_new));
    }
    Ok((rho, v, matvecs))
}

fn run_davidson<F>(
    dim: usize,
    gaps: &[f64],
    sigma: &mut F,
    options: &StabilityOptions,
) -> Result<DavidsonResult>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    // A FLOOR on the tracked roots: `davidson_lowest` only drives the first
    // `n_states` residuals down, and converging a single root is exactly how
    // the lowest one gets skipped (module docs / `verify_lowest`).
    let n_states = options.n_roots.max(4).min(dim);
    let block = (n_states + options.block_buffer.max(3)).min(dim);
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&p, &q| gaps[p].partial_cmp(&gaps[q]).expect("finite orbital gaps"));
    // The guess is the unit vectors on the smallest orbital-energy gaps PLUS
    // one deterministic pseudo-random vector. The unit vectors are the good
    // physical guess; the random one has GENERIC overlap with every
    // eigenvector, which is what stops a low root whose Δε is unremarkable
    // from being invisible to the whole starting subspace.
    let mut guess: Vec<Vec<f64>> = order[..block.saturating_sub(1).max(1).min(block)]
        .iter()
        .map(|&k| {
            let mut v = vec![0.0; dim];
            v[k] = 1.0;
            v
        })
        .collect();
    if guess.len() < block {
        guess.push(probe_vector(dim, 0x5741_4c4b_4552_0001));
    }
    let owned_gaps = gaps.to_vec();
    // The Davidson preconditioner is `r / (diag − θ)` with a clamped
    // denominator. `diag = Δε` is the ORBITAL-ENERGY diagonal, not the full
    // operator diagonal: it is only a preconditioner, and using it keeps the
    // stability solve on the same footing as the TDA one.
    let mut preconditioner = |residual: &[f64], theta: f64| -> Vec<f64> {
        residual
            .iter()
            .enumerate()
            .map(|(k, &value)| value / clamped_denominator(owned_gaps[k], theta))
            .collect()
    };
    let davidson_options = DavidsonOptions {
        n_states,
        tolerance: options.tolerance,
        max_iterations: options.max_iterations,
        max_subspace: options.max_subspace.max(2 * block),
        block_size: block,
    };
    let mut result = davidson_lowest(dim, sigma, &mut preconditioner, guess, &davidson_options)?;
    // Keep only the roots the caller asked for; the extra ones were the
    // safety floor, not a promise.
    let keep = options.n_roots.min(result.eigenvalues.len());
    result.eigenvalues.truncate(keep);
    result.eigenvectors.truncate(keep);
    Ok(result)
}

/// Run the Davidson and then VERIFY it found the minimum. Returns the
/// (possibly corrected) result, the total operator applications, and the
/// Davidson value that the descent overturned, if any.
pub(super) fn solve_channel<F>(
    dim: usize,
    gaps: &[f64],
    sigma: &mut F,
    options: &StabilityOptions,
) -> Result<(DavidsonResult, usize, Option<f64>)>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let mut davidson = run_davidson(dim, gaps, sigma, options)?;
    let mut matvecs = davidson.matvec_count;
    let (found, spent) = verify_lowest(dim, gaps, sigma, &davidson, options)?;
    matvecs += spent;
    let mut overturned = None;
    if let Some((rho, vector)) = found {
        overturned = davidson.eigenvalues.first().copied();
        if davidson.eigenvalues.is_empty() {
            davidson.eigenvalues.push(rho);
            davidson.eigenvectors.push(vector);
        } else {
            davidson.eigenvalues[0] = rho;
            davidson.eigenvectors[0] = vector;
            // The remaining Ritz values were computed above a root that was
            // not the minimum, so they are no longer an ordered spectrum.
            davidson.eigenvalues.truncate(1);
            davidson.eigenvectors.truncate(1);
        }
        // The descent is not run to the Davidson's tolerance, so the value it
        // rescued is NOT a converged eigenvalue: it says the reference is
        // lower than the Davidson claimed, and it says so with
        // `converged = false`.
        davidson.converged = false;
    }
    davidson.matvec_count = matvecs;
    Ok((davidson, matvecs, overturned))
}

/// The independent check that the Davidson found the MINIMUM and not merely
/// an eigenvalue: two Rayleigh-quotient descents from deterministic random
/// starts, plus one restarted from the Davidson's own vector (which must be a
/// fixed point). Returns `(lowest, vector, matvecs)`, replacing the Davidson's
/// pair only when something strictly lower was found.
fn verify_lowest<F>(
    dim: usize,
    gaps: &[f64],
    sigma: &mut F,
    davidson: &DavidsonResult,
    options: &StabilityOptions,
) -> Result<(Option<(f64, Vec<f64>)>, usize)>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    if !options.verify_lowest || options.verify_steps == 0 || dim == 0 {
        return Ok((None, 0));
    }
    let reported = match davidson.eigenvalues.first() {
        Some(value) => *value,
        None => return Ok((None, 0)),
    };
    let mut best: Option<(f64, Vec<f64>)> = None;
    let mut matvecs = 0usize;
    let mut starts: Vec<Vec<f64>> = vec![
        probe_vector(dim, 0x5354_4142_494c_4954),
        probe_vector(dim, 0x594d_5f30_3137_4b21),
    ];
    if let Some(vector) = davidson.eigenvectors.first() {
        starts.push(vector.clone());
    }
    for start in starts {
        let (rho, vector, spent) =
            descend_rayleigh_quotient(dim, gaps, sigma, start, options.verify_steps)?;
        matvecs += spent;
        if best.as_ref().is_none_or(|(value, _)| rho < *value) {
            best = Some((rho, vector));
        }
    }
    let (rho, vector) = best.expect("at least one probe");
    // Only a STRICT improvement beyond the solver's own error bar counts;
    // otherwise the descent is confirming the Davidson.
    if rho < reported - options.tolerance.max(1.0e-12) {
        return Ok((Some((rho, vector)), matvecs));
    }
    Ok((None, matvecs))
}

pub(super) fn assemble_report(
    channel: StabilityChannel,
    davidson: DavidsonResult,
    matvec_count: usize,
    spaces: &[(&OvSpace, SpinChannel)],
    options: &StabilityOptions,
) -> StabilityReport {
    let resolution = options.resolved_resolution();
    let eigenvalues = davidson.eigenvalues.clone();
    let lowest = eigenvalues.first().copied().unwrap_or(f64::NAN);
    let eigenvector = davidson
        .eigenvectors
        .first()
        .cloned()
        .unwrap_or_else(Vec::new);
    let verdict = if !lowest.is_finite() {
        StabilityVerdict::Indefinite { lowest, resolution }
    } else if lowest > resolution {
        StabilityVerdict::Stable
    } else if lowest < -resolution {
        StabilityVerdict::Unstable { lowest }
    } else {
        StabilityVerdict::Indefinite { lowest, resolution }
    };

    // Dominant components, over every spin block of the flat layout.
    let mut dominant: Vec<StabilityExcitation> = Vec::new();
    let mut offset = 0usize;
    for (space, spin) in spaces {
        let n_virt = space.virtuals.len();
        for (pos_i, &i) in space.occupied.iter().enumerate() {
            for (pos_a, &a) in space.virtuals.iter().enumerate() {
                let index = offset + pos_i * n_virt + pos_a;
                let Some(&value) = eigenvector.get(index) else {
                    continue;
                };
                if value.abs() >= 0.1 {
                    dominant.push(StabilityExcitation {
                        from: i,
                        to: a,
                        amplitude: value,
                        channel: *spin,
                    });
                }
            }
        }
        offset += space.dim();
    }
    dominant.sort_by(|p, q| {
        q.amplitude
            .abs()
            .partial_cmp(&p.amplitude.abs())
            .expect("finite amplitudes")
    });
    dominant.truncate(6);

    let mut warnings = Vec::new();
    if !davidson.converged {
        warnings.push(format!(
            "{WARNING_PREFIX} {}: the Davidson did NOT converge — largest root residual {:.3e} \
             after {} iteration(s) (tolerance {:.1e}, max_iterations {}); the eigenvalues are \
             returned with converged = false and the verdict below is NOT a converged statement",
            channel.label(),
            davidson.max_residual,
            davidson.iterations,
            options.tolerance,
            options.max_iterations
        ));
    }
    match verdict {
        StabilityVerdict::Unstable { lowest } => {
            let dominant_text = match dominant.first() {
                Some(entry) => format!(
                    " The eigenvector is dominated by {}, and rotating the orbitals along it \
                     lowers the energy.",
                    entry.describe(channel)
                ),
                None => String::new(),
            };
            let saddle = match channel {
                StabilityChannel::ExternalSpin => {
                    "the restricted solution is NOT a minimum but a SADDLE with respect to spin \
                     polarization"
                }
                StabilityChannel::ExternalGeneralized => {
                    "the collinear solution is NOT a minimum but a SADDLE with respect to tilting \
                     its spins"
                }
                _ => "the SCF solution is NOT a minimum but a SADDLE of the energy",
            };
            warnings.push(format!(
                "{WARNING_PREFIX} {}: {saddle} — the lowest eigenvalue of the electronic Hessian \
                 is {lowest:.6e} Eh.{dominant_text} ACTION: {}. Every quantity computed on this \
                 reference (gradient, Hessian, frequencies, α/β/γ, Raman, phonons) is a \
                 derivative AT A SADDLE and inherits this warning",
                channel.label(),
                channel.action()
            ));
        }
        StabilityVerdict::Indefinite { lowest, resolution } => {
            warnings.push(format!(
                "{WARNING_PREFIX} {}: the lowest eigenvalue {lowest:.6e} Eh is inside the \
                 resolution {resolution:.1e} Eh, so its SIGN is not resolvable — the reference is \
                 soft or nearly degenerate in this channel and is reported as neither stable nor \
                 unstable. Tighten `tolerance`/`resolution` or treat the reference as suspect",
                channel.label()
            ));
        }
        StabilityVerdict::Stable => {}
    }
    // g-xTB is parametrized on real densities. The exchange of an imaginary
    // density follows from its covariant spinor form, and that term alone
    // decides the sign here.
    if channel == StabilityChannel::ExternalComplex && !matches!(verdict, StabilityVerdict::Stable)
    {
        warnings.push(format!(
            "{WARNING_PREFIX} {}: this verdict rests on the exchange energy of an imaginary \
             density, which g-xTB takes from the covariant spinor form of its exchange and which \
             its parametrization never saw",
            channel.label()
        ));
    }

    let (n_occupied, n_virtual) = spaces
        .first()
        .map(|(space, _)| (space.occupied.len(), space.virtuals.len()))
        .unwrap_or((0, 0));
    StabilityReport {
        channel,
        eigenvalues,
        lowest,
        eigenvector,
        dominant,
        verdict,
        resolution,
        converged: davidson.converged,
        iterations: davidson.iterations,
        max_residual: davidson.max_residual,
        matvec_count,
        rotation_residual: None,
        n_occupied,
        n_virtual,
        warnings,
    }
}

// ---------------------------------------------------------------------------
// The solver's own measurement of the same operator (design §17.4)
// ---------------------------------------------------------------------------

/// `⟨x, A x⟩_g / ⟨x, x⟩_g` for the INTERNAL REAL channel, measured with the
/// response solver's own [`super::solver::operator_apply`] and its own
/// signed-occupation metric — the quantity
/// [`IndefiniteStrategy::Refuse`][refuse] tests the sign of.
///
/// [refuse]: super::solver::IndefiniteStrategy::Refuse
///
/// This is the second route of design §17.4's agreement gate, and it is the one
/// that checks the METRIC: the CG measures curvature in `⟨,⟩_g` while the
/// Davidson diagonalizes in the plain inner product, and the two coincide only
/// because `g = f_max` is uniform on the resonant block at integer filling. If
/// that ever stops being true, this quotient and the eigenvalue part company
/// and the disagreement is a finding, not a rounding error.
///
/// It is also what turns a negative-curvature refusal into a diagnosis: the
/// refusing CG direction `p` gives `λ_min ≤ ⟨p, Ap⟩_g / ⟨p, p⟩_g < 0`, so a
/// refusal is an upper bound on the very eigenvalue this module reports.
pub fn solver_rayleigh_quotient(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    amplitudes: &[f64],
) -> Result<f64> {
    let (propagator, _) = restricted_reference(&generated.electronic_state)?;
    let space = OvSpace::from_propagator(&propagator);
    if amplitudes.len() != space.dim() {
        return Err(GxtbError::DimensionMismatch {
            context: "stability: Rayleigh-quotient amplitudes".to_string(),
            expected: space.dim().to_string(),
            actual: amplitudes.len().to_string(),
        });
    }
    let x = space.unflatten(amplitudes, propagator.num_orbitals());
    let system = ResponseSystem::molecular_restricted(&propagator)?;
    let amplitude = Amplitude::from_ov_matrices(&system, &[&x])?;
    let image = {
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let mut kernel = |density: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(cpscf_analytic_kernel_apply(
                state,
                potential,
                scf_options,
                density.single()?,
            )?))
        };
        operator_apply(&system, &mut kernel, &amplitude)?
    };
    let metric = system.metric();
    let numerator = metric.inner(&amplitude, &image)?;
    let denominator = metric.inner(&amplitude, &amplitude)?;
    if !(denominator > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "stability: ⟨x, x⟩_g = {denominator} is not positive; the amplitude vector is null \
             in the signed-occupation metric"
        )));
    }
    Ok(numerator / denominator)
}

// ---------------------------------------------------------------------------
// Orbital rotation — the falsifier's other half (design §17.3/§17.4)
// ---------------------------------------------------------------------------

/// The occupied-block coefficients after rotating along `x` by `theta`:
/// `C_occ(θ) = [C exp(θ G)]_occ` with `G` the real antisymmetric generator
/// whose `(a, i)` block is `sign · x` (design §17.3 "the eigenvector is returned
/// so that an instability can be FOLLOWED").
///
/// `sign` is `+1` for the spin-free rotation and `±1` per spin for the spin
/// (triplet) rotation; the exponential is taken to full order by scaling and
/// squaring the MO-basis generator, so `θ` is a true rotation angle and the
/// rotated density is idempotent in the `S` metric to machine precision.
pub fn rotated_occupied_coefficients(
    propagator: &OccVirtResponsePropagator,
    x: &Matrix,
    theta: f64,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let mut generator = Matrix::zeros(norb, norb);
    for &i in &occupied {
        for &a in &virtuals {
            let value = theta * x[(a, i)];
            generator[(a, i)] = value;
            generator[(i, a)] = -value;
        }
    }
    let rotation = matrix_exponential(&generator)?;
    let full = propagator.orbital_coefficients.mul(&rotation)?;
    let mut occupied_block = Matrix::zeros(full.nrows(), occupied.len());
    for (column, &i) in occupied.iter().enumerate() {
        for row in 0..full.nrows() {
            occupied_block[(row, column)] = full[(row, i)];
        }
    }
    Ok(occupied_block)
}

/// `exp(M)` by scaling-and-squaring with a truncated Taylor series. Used only
/// by the rotation gate, where `‖M‖` is a small angle.
pub(super) fn matrix_exponential(m: &Matrix) -> Result<Matrix> {
    let n = m.nrows();
    let norm = m.max_abs() * n as f64;
    let squarings = if norm > 0.5 {
        (norm / 0.5).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 1.0 / f64::from(1u32 << squarings.min(30));
    let scaled = m.scaled(scale);
    let mut result = Matrix::identity(n);
    let mut term = Matrix::identity(n);
    for k in 1..=18u32 {
        term = term.mul(&scaled)?;
        term = term.scaled(1.0 / f64::from(k));
        result.add_assign(&term)?;
    }
    for _ in 0..squarings {
        result = result.mul(&result)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::kernel::{apply_singlet_kernel, apply_triplet_kernel};
    use crate::scf::UnrestrictedScfInput;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn scf_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options
    }

    fn water() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    /// Closed-shell H₂ at bond length `r` (bohr).
    fn hydrogen(r: f64) -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, r],
                },
            ],
            0,
        )
        .expect("H2")
    }

    fn state(molecule: &Molecule) -> GeneratedScfState {
        calculator()
            .generate_scf_state(molecule, scf_options())
            .expect("SCF")
    }

    fn options(n_roots: usize) -> StabilityOptions {
        StabilityOptions {
            n_roots,
            tolerance: 1.0e-8,
            ..StabilityOptions::default()
        }
    }

    /// `h_core = H0 + H0-anisotropy` — the one-electron matrix the SCF drivers
    /// were handed (`integrals::cycle_build`).
    fn h_core(state: &ElectronicState) -> Matrix {
        let mut core = state
            .h0_hamiltonian
            .clone()
            .expect("H0 on the converged state");
        if let Some(anisotropy) = state.h0_anisotropy.as_ref() {
            core.add_assign(anisotropy).expect("H0 + anisotropy");
        }
        core
    }

    /// The PRODUCTION electronic energy at an arbitrary `(P_α, P_β)` pair —
    /// the unrestricted assembly itself, not a re-derivation of it. Validated
    /// at the converged point by `the_energy_route_reproduces_the_scf` below.
    fn electronic_energy(
        generated: &mut GeneratedScfState,
        alpha: &Matrix,
        beta: &Matrix,
    ) -> Result<f64> {
        let mut total = alpha.clone();
        total.add_assign(beta)?;
        let input = UnrestrictedScfInput {
            h_core: h_core(&generated.electronic_state),
            overlap: generated.overlap.clone(),
            alpha_electrons: 0,
            beta_electrons: 0,
            initial_alpha_density: None,
            initial_beta_density: None,
        };
        let variables = generated.scc_potential.scc_variables_from_density(&total)?;
        let (_, _, energy) = crate::integrals::build_generated_unrestricted_focks_for_variables(
            &input,
            &mut generated.scc_potential,
            alpha,
            beta,
            &variables,
        )?;
        Ok(energy)
    }

    /// `P_σ(θ)` for a rotation along `x` with per-spin sign `sign`
    /// (occupation 1 per spin).
    fn rotated_spin_density(
        propagator: &OccVirtResponsePropagator,
        x: &Matrix,
        theta: f64,
        sign: f64,
    ) -> Result<Matrix> {
        let occupied = rotated_occupied_coefficients(propagator, x, sign * theta)?;
        occupied.mul(&occupied.transpose())
    }

    /// The energy route reproduces the converged SCF at the reference point:
    /// same electronic energy to 1e-10 Eh. Without this the rotation gates
    /// below would be measuring a functional the SCF never minimized.
    #[test]
    fn the_energy_route_reproduces_the_scf() {
        let mut generated = state(&water());
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let half = density.scaled(0.5);
        let energy = electronic_energy(&mut generated, &half, &half).expect("energy");
        let reference = generated.scf.energy_electronic;
        assert!(
            (energy - reference).abs() < 1.0e-10,
            "the unrestricted assembly at (P/2, P/2) gives {energy:.12} Eh but the restricted \
             SCF converged to {reference:.12} Eh — the rotation gates would be measuring a \
             different functional"
        );
    }

    /// THE FALSIFIER (design §17.4). For every channel the Davidson eigenvalue
    /// is the second derivative of the PRODUCTION energy functional under the
    /// orbital rotation the eigenvector names:
    ///
    /// ```text
    ///   E(θ) + E(−θ) − 2E(0) = 2 f_max λ θ² + O(θ⁴)
    /// ```
    ///
    /// This pins the SIGN (so "following the instability lowers the energy" is
    /// asserted, not asserted-about), the CHANNEL and the MAGNITUDE.
    ///
    /// **It matters, and this was measured, not assumed.** Swapping the two
    /// rotations — spin-free for the triplet, `±` per spin for the singlet —
    /// makes water's singlet quotient land at `0.648743` against the
    /// eigenvalue `0.644250`, a residual of `4.49e-3 Eh` that does NOT shrink
    /// with `θ` (`4.4927e-3 → 4.4948e-3 → 4.4953e-3` over `θ = 8/4/2 e-3`).
    /// The `O(θ²)`-rate assertion is what names that as DISAGREEMENT rather
    /// than truncation; a bare tolerance would have had to be looser than the
    /// defect to pass the correct code, and would then have passed the wrong
    /// code too. `0.648743` is exactly `⟨x_singlet, A_triplet x_singlet⟩`,
    /// which is what a swapped channel must give.
    #[test]
    fn stability_matches_the_rotated_energy() {
        for (label, molecule) in [
            ("water", water()),
            ("H2 (equilibrium)", hydrogen(1.4)),
            ("H2 (stretched)", hydrogen(5.0)),
        ] {
            for channel in [
                StabilityChannel::InternalReal,
                StabilityChannel::ExternalSpin,
            ] {
                let mut generated = state(&molecule);
                let report =
                    stability_channel(&mut generated, &scf_options(), channel, &options(1))
                        .expect("stability channel");
                assert!(
                    report.converged,
                    "{label}/{channel:?}: Davidson unconverged"
                );
                let (propagator, _) =
                    restricted_reference(&generated.electronic_state).expect("reference");
                let space = OvSpace::from_propagator(&propagator);
                let x = space.unflatten(&report.eigenvector, propagator.num_orbitals());
                let beta_sign = match channel {
                    StabilityChannel::InternalReal => 1.0,
                    _ => -1.0,
                };
                let steps = [8.0e-3_f64, 4.0e-3, 2.0e-3];
                let mut quotients = Vec::with_capacity(steps.len());
                for theta in steps {
                    let mut energies = Vec::new();
                    for step in [theta, -theta, 0.0] {
                        let alpha = rotated_spin_density(&propagator, &x, step, 1.0)
                            .expect("alpha density");
                        let beta = rotated_spin_density(&propagator, &x, step, beta_sign)
                            .expect("beta density");
                        energies.push(
                            electronic_energy(&mut generated, &alpha, &beta).expect("energy"),
                        );
                    }
                    // E(θ) + E(−θ) − 2E(0) = 2 f_max λ θ² + O(θ⁴), f_max = 2.
                    quotients.push(
                        (energies[0] + energies[1] - 2.0 * energies[2])
                            / (2.0 * 2.0 * theta * theta),
                    );
                }
                let residuals: Vec<f64> = quotients
                    .iter()
                    .map(|value| (value - report.lowest).abs())
                    .collect();
                // Evidence that the residual is TRUNCATION and not
                // disagreement: the leading error is O(θ²), so halving θ must
                // shrink it by ≈4 (design §15(a) cross-gate discipline).
                for window in 0..residuals.len() - 1 {
                    let ratio = residuals[window] / residuals[window + 1].max(1.0e-14);
                    assert!(
                        ratio > 3.0,
                        "{label}/{channel:?}: the FD second derivative does NOT converge to the \
                         eigenvalue at the O(θ²) rate — residuals {:?} at θ = {steps:?}; λ = \
                         {:.9e}, quotients {:?}",
                        residuals,
                        report.lowest,
                        quotients
                    );
                }
                // Richardson on the last two steps removes the O(θ²) term.
                let extrapolated = (4.0 * quotients[2] - quotients[1]) / 3.0;
                let residual = (extrapolated - report.lowest).abs();
                assert!(
                    residual < 5.0e-8 * report.lowest.abs().max(1.0),
                    "{label}/{channel:?}: λ = {:.9e} Eh but the Richardson-extrapolated second \
                     derivative of the PRODUCTION energy under this rotation is \
                     {extrapolated:.9e} Eh (residual {residual:.3e}); raw quotients {quotients:?}",
                    report.lowest
                );
                eprintln!(
                    "STAB {label} {channel:?}: λ_min = {:+.6e} Eh, rotated-energy Richardson \
                     residual {residual:.2e} (raw residuals {:.2e} → {:.2e} → {:.2e})",
                    report.lowest, residuals[0], residuals[1], residuals[2]
                );
            }
        }
    }

    /// Two routes onto one operator (design §17.4). The production channels are
    /// applied through the response solver's `operator_apply` / the coupled
    /// UCPHF kernel; the SPIN-ADAPTED TDA kernels of `response::kernel` are an
    /// independent second wiring of the same physics, and `A = Δε + 2·𝒦^{S/T}`
    /// must reproduce them elementwise.
    #[test]
    fn the_channels_agree_with_the_spin_adapted_tda_kernels() {
        let mut generated = state(&water());
        let (propagator, half) = restricted_reference(&generated.electronic_state).expect("ref");
        let space = OvSpace::from_propagator(&propagator);
        let norb = propagator.num_orbitals();
        let dim = space.dim();
        let mut probe = vec![0.0; dim];
        let mut seed = 20_260_907u64;
        for value in probe.iter_mut() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *value = (seed as f64 / u64::MAX as f64) - 0.5;
        }
        let x = space.unflatten(&probe, norb);
        let one_sided =
            transition_density_from_amplitudes(&propagator, &x).expect("transition density");
        let options = scf_options();

        // Singlet: the solver route vs Δε + 2·𝒦^S.
        let system = ResponseSystem::molecular_restricted(&propagator).expect("system");
        let amplitude = Amplitude::from_ov_matrices(&system, &[&x]).expect("amplitude");
        let solver_route = {
            let state = &generated.electronic_state;
            let potential = &mut generated.scc_potential;
            let mut kernel = |density: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(cpscf_analytic_kernel_apply(
                    state,
                    potential,
                    &options,
                    density.single()?,
                )?))
            };
            let image = operator_apply(&system, &mut kernel, &amplitude).expect("operator");
            space.flatten(&image.to_ov_matrices(&system).expect("ov")[0])
        };
        let tda_route = {
            let state = &generated.electronic_state;
            let kernel =
                apply_singlet_kernel(state, &mut generated.scc_potential, &options, &one_sided)
                    .expect("singlet kernel");
            let coupling = project_occ_virt(&propagator, &kernel).expect("project");
            let mut out = space.flatten(&coupling);
            for value in out.iter_mut() {
                *value *= 2.0;
            }
            add_gaps(&mut out, &probe, &space);
            out
        };
        let worst = solver_route
            .iter()
            .zip(tda_route.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale = solver_route.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            worst < 1.0e-11 * scale.max(1.0),
            "the singlet stability operator disagrees with 2·𝒦^S by {worst:e} (scale {scale:e})"
        );

        // Triplet: the UCPHF route vs Δε + 2·𝒦^T.
        let ucphf_route = {
            let state = &generated.electronic_state;
            let d = symmetric_embedding(&propagator, &x).expect("embedding");
            let minus = d.scaled(-1.0);
            let (alpha, _) = ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                &half,
                &half,
                &d,
                &minus,
            )
            .expect("ucphf");
            let coupling = project_occ_virt(&propagator, &alpha).expect("project");
            let mut out = space.flatten(&coupling);
            add_gaps(&mut out, &probe, &space);
            out
        };
        let tda_triplet = {
            let state = &generated.electronic_state;
            let kernel = apply_triplet_kernel(state, &generated.scc_potential, &one_sided)
                .expect("triplet kernel");
            let coupling = project_occ_virt(&propagator, &kernel).expect("project");
            let mut out = space.flatten(&coupling);
            for value in out.iter_mut() {
                *value *= 2.0;
            }
            add_gaps(&mut out, &probe, &space);
            out
        };
        let worst = ucphf_route
            .iter()
            .zip(tda_triplet.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale = ucphf_route.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            worst < 1.0e-11 * scale.max(1.0),
            "the triplet stability operator disagrees with 2·𝒦^T by {worst:e} (scale {scale:e})"
        );
    }

    /// The channel and verdict identifiers round-trip, and every channel has
    /// a distinct one. The three surfaces (CLI, Python, ASE) name channels by
    /// these strings, so a collision or a drift would put a stability number
    /// under the wrong channel — the one failure this type exists to prevent.
    #[test]
    fn channel_and_verdict_identifiers_round_trip() {
        let mut seen: Vec<&str> = Vec::new();
        for channel in StabilityChannel::all() {
            let id = channel.id();
            assert!(!seen.contains(&id), "duplicate channel id {id}");
            seen.push(id);
            assert_eq!(StabilityChannel::from_id(id).expect("round trip"), channel);
            assert!(!channel.label().is_empty());
        }
        let error = StabilityChannel::from_id("singlet").expect_err("unknown id must refuse");
        let message = format!("{error}");
        for channel in StabilityChannel::all() {
            assert!(
                message.contains(channel.id()),
                "the refusal must list every accepted channel, missing {}",
                channel.id()
            );
        }
        assert_eq!(StabilityVerdict::Stable.id(), "stable");
        assert_eq!(StabilityVerdict::Unstable { lowest: -1.0 }.id(), "unstable");
        assert_eq!(
            StabilityVerdict::Indefinite {
                lowest: 0.0,
                resolution: 1.0
            }
            .id(),
            "indefinite"
        );
    }

    /// NON-VACUITY of the external-complex channel. Every charge-type kernel
    /// (γ2/3/4, first order, AES, D4, VSH, spin) annihilates an antisymmetric
    /// density through the symmetrized Mulliken convention, so `A − B` is
    /// `Δε` PLUS the antisymmetric exchange and nothing else. If that exchange
    /// term were zero the channel would be a restatement of the HOMO–LUMO gap
    /// and would carry no information at all — so this measures the shift and
    /// asserts it is resolvable, on both the stable and the unstable fixture.
    ///
    /// It is also the one gate that can see the kernel at all: the complex
    /// channel's falsifier at the energy level would need a COMPLEX density,
    /// which the real production energy assembly cannot evaluate (design §8.2
    /// gate (iii), the imaginary response and magnetizability, is the route that will).
    #[test]
    fn the_complex_channel_is_not_just_the_orbital_energy_gap() {
        for (label, molecule) in [("water", water()), ("H2 (stretched)", hydrogen(5.0))] {
            let mut generated = state(&molecule);
            let report = stability_channel(
                &mut generated,
                &scf_options(),
                StabilityChannel::ExternalComplex,
                &options(2),
            )
            .expect("complex channel");
            let (propagator, _) =
                restricted_reference(&generated.electronic_state).expect("reference");
            let space = OvSpace::from_propagator(&propagator);
            let smallest_gap = space.gaps.iter().copied().fold(f64::INFINITY, f64::min);
            let shift = report.lowest - smallest_gap;
            eprintln!(
                "STAB {label} ExternalComplex: λ_min = {:+.6e} Eh, smallest Δε = \
                 {smallest_gap:+.6e} Eh, antisymmetric-exchange shift {shift:+.3e} Eh",
                report.lowest
            );
            assert!(
                shift.abs() > 1.0e-4,
                "{label}: the A−B channel came out {:.9e} Eh against a smallest orbital-energy \
                 gap of {smallest_gap:.9e} Eh — a shift of {shift:.3e} Eh. The antisymmetric \
                 exchange kernel is doing nothing, so this channel is a restatement of the \
                 HOMO–LUMO gap and reports no stability information",
                report.lowest
            );
        }
    }

    /// The stability operator is SYMMETRIC in the plain inner product (which
    /// is what makes the Davidson's Rayleigh–Ritz legitimate) — measured on
    /// every restricted channel with two independent random probes.
    #[test]
    fn every_channel_operator_is_symmetric() {
        let mut generated = state(&water());
        let (propagator, half) = restricted_reference(&generated.electronic_state).expect("ref");
        let space = OvSpace::from_propagator(&propagator);
        let norb = propagator.num_orbitals();
        let dim = space.dim();
        let make = |seed: u64| {
            let mut state = seed;
            (0..dim)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state as f64 / u64::MAX as f64) - 0.5
                })
                .collect::<Vec<f64>>()
        };
        let p = make(11);
        let q = make(97);
        let options = scf_options();
        let shell_charges = generated.shell_charges.clone();
        let system = ResponseSystem::molecular_restricted(&propagator).expect("system");
        for channel in StabilityChannel::restricted_channels() {
            let apply = |flat: &[f64], generated: &mut GeneratedScfState| -> Vec<f64> {
                let x = space.unflatten(flat, norb);
                let state = &generated.electronic_state;
                match channel {
                    StabilityChannel::InternalReal => {
                        let amplitude =
                            Amplitude::from_ov_matrices(&system, &[&x]).expect("amplitude");
                        let potential = &mut generated.scc_potential;
                        let mut kernel = |density: &Density<f64>| -> Result<Density<f64>> {
                            Ok(Density::restricted(cpscf_analytic_kernel_apply(
                                state,
                                potential,
                                &options,
                                density.single()?,
                            )?))
                        };
                        let image =
                            operator_apply(&system, &mut kernel, &amplitude).expect("operator");
                        space.flatten(&image.to_ov_matrices(&system).expect("ov")[0])
                    }
                    StabilityChannel::ExternalSpin => {
                        let d = symmetric_embedding(&propagator, &x).expect("embedding");
                        let minus = d.scaled(-1.0);
                        let (alpha, _) = ucphf_analytic_kernel_apply(
                            state,
                            &mut generated.scc_potential,
                            &options,
                            &half,
                            &half,
                            &d,
                            &minus,
                        )
                        .expect("ucphf");
                        let coupling = project_occ_virt(&propagator, &alpha).expect("project");
                        let mut out = space.flatten(&coupling);
                        add_gaps(&mut out, flat, &space);
                        out
                    }
                    _ => {
                        let a = antisymmetric_embedding(&propagator, &x).expect("embedding");
                        let kernel = crate::magnetic::antisymmetric_exchange_kernel(
                            &generated.scc_potential,
                            &shell_charges,
                            &a,
                        )
                        .expect("antisym kernel")
                        .unwrap_or_else(|| Matrix::zeros(a.nrows(), a.ncols()));
                        let coupling = project_occ_virt(&propagator, &kernel).expect("project");
                        let mut out = space.flatten(&coupling);
                        for value in out.iter_mut() {
                            *value *= 2.0;
                        }
                        add_gaps(&mut out, flat, &space);
                        out
                    }
                }
            };
            let ap = apply(&p, &mut generated);
            let aq = apply(&q, &mut generated);
            let left: f64 = q.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
            let right: f64 = p.iter().zip(aq.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (left - right).abs() < 1.0e-11 * left.abs().max(1.0),
                "{channel:?}: ⟨q, Ap⟩ = {left} vs ⟨p, Aq⟩ = {right}"
            );
        }
    }

    /// A stable reference is returned untouched: no descents, same energy.
    #[test]
    fn stabilize_leaves_a_stable_reference_alone() {
        let calculator = calculator();
        let molecule = water();
        let options = StabilizeOptions::default();
        let (report, state) =
            stabilize(&calculator, &molecule, &scf_options(), &options).expect("stabilize");
        assert!(report.descents.is_empty(), "descents on stable water");
        assert!(report.stabilized, "water is not reported stable");
        assert!(report.converged);
        eprintln!(
            "stability following water: stable, energy {:.10} Eh, {} channels",
            state.scf.energy_electronic,
            report.final_analysis.reports.len()
        );
    }

    /// Stretched H₂ (4 bohr): the RHF solution is triplet-unstable
    /// (Coulson–Fischer point). The triplet channel is EXTERNAL (RHF → UHF),
    /// so stabilize reports it and does not follow it: the reference stays
    /// restricted, its energy untouched, and the warning says how to choose
    /// the unrestricted class explicitly.
    #[test]
    fn stabilize_reports_but_never_follows_the_triplet_instability() {
        let calculator = calculator();
        let molecule = hydrogen(4.0);
        let options = StabilizeOptions::default();
        let (report, state) =
            stabilize(&calculator, &molecule, &scf_options(), &options).expect("stabilize");
        let triplet = report
            .initial
            .reports
            .iter()
            .find(|r| r.channel == StabilityChannel::ExternalSpin)
            .expect("the triplet channel runs on a restricted reference");
        assert!(
            triplet.verdict.is_unstable(),
            "stretched H2 is not triplet-unstable"
        );
        assert!(
            report.descents.is_empty(),
            "an external channel was followed"
        );
        assert!(
            state.unrestricted_scf.is_none(),
            "the reference class changed"
        );
        assert!(
            !report.stabilized,
            "an unfollowed instability reported as stabilized"
        );
        assert!(
            report.warnings.iter().any(|w| w.contains("NOT followed")),
            "no warning for the unfollowed external instability: {:?}",
            report.warnings
        );
        assert!(
            options_for_stabilized_reference(&molecule, &scf_options(), &report, &state)
                .expect("options")
                .is_none(),
            "no descent, so the input options stand"
        );
    }

    /// The SAME instability inside the class the caller chose: forced UHF
    /// (`force_unrestricted`) on stretched H₂ converges to the spin-symmetric
    /// point, which is a saddle of the UHF energy — the UHF → UHF internal
    /// channel carries the triplet direction. Following it stays unrestricted
    /// and lands in the lower broken-symmetry basin, which analyses stable.
    #[test]
    fn stabilize_follows_the_internal_instability_of_a_forced_uhf() {
        let calculator = calculator();
        let molecule = hydrogen(4.0);
        let mut forced = scf_options();
        forced.force_unrestricted = true;
        let options = StabilizeOptions::default();
        let (report, state) =
            stabilize(&calculator, &molecule, &forced, &options).expect("stabilize");
        assert!(
            !report.descents.is_empty(),
            "no descent taken on the spin-symmetric forced UHF: {:?}",
            report
                .initial
                .reports
                .iter()
                .map(|r| (r.channel, r.lowest))
                .collect::<Vec<_>>()
        );
        let first = &report.descents[0];
        assert_eq!(first.channel, StabilityChannel::UnrestrictedInternal);
        assert!(first.eigenvalue < 0.0);
        assert!(
            first.energy_before - first.energy_after > 1.0e-6,
            "no energy drop: {} -> {}",
            first.energy_before,
            first.energy_after
        );
        assert!(
            state.unrestricted_scf.is_some(),
            "the followed state is not unrestricted"
        );
        assert!(
            report.stabilized,
            "the followed UHF state is not stable: {:?}",
            report
                .final_analysis
                .reports
                .iter()
                .map(|r| (r.channel, r.lowest))
                .collect::<Vec<_>>()
        );
        let follow = options_for_stabilized_reference(&molecule, &forced, &report, &state)
            .expect("options")
            .expect("a descent was taken");
        assert!(follow.force_unrestricted, "the requested class was dropped");
        assert!(follow.initial_spin_density.is_some() && follow.initial_density.is_none());
        eprintln!(
            "stability following forced-UHF H2@4bohr: {} descent(s), E {before:.8} -> {after:.8} Eh",
            report.descents.len(),
            before = report
                .descents
                .first()
                .map(|d| d.energy_before)
                .unwrap_or(f64::NAN),
            after = report
                .descents
                .last()
                .map(|d| d.energy_after)
                .unwrap_or(f64::NAN),
        );
    }

    /// A stable UHF reference (methyl radical): the unrestricted channel
    /// runs and nothing descends.
    #[test]
    fn stabilize_leaves_a_stable_uhf_reference_alone() {
        use crate::molecule::CoordinateUnit;
        let calculator = calculator();
        let methyl = Molecule::from_xyz_file("data/methyl.xyz", CoordinateUnit::Angstrom)
            .unwrap_or_else(|_| {
                Molecule::with_charge_and_multiplicity(
                    vec![
                        Atom {
                            atomic_number: 6,
                            position: [0.0, 0.0, 0.0],
                        },
                        Atom {
                            atomic_number: 1,
                            position: [0.0, 0.0, 2.05],
                        },
                        Atom {
                            atomic_number: 1,
                            position: [1.78, 0.0, -0.68],
                        },
                        Atom {
                            atomic_number: 1,
                            position: [-1.78, 0.0, -0.68],
                        },
                    ],
                    0,
                    2,
                )
                .expect("CH3")
            });
        let options = StabilizeOptions::default();
        let (report, _) =
            stabilize(&calculator, &methyl, &scf_options(), &options).expect("stabilize");
        assert!(
            report.initial.unrestricted,
            "CH3 did not converge unrestricted"
        );
        eprintln!(
            "stability following CH3: {} descent(s), stabilized = {}",
            report.descents.len(),
            report.stabilized
        );
    }

    /// A Γ-point periodic cell analyses without a cell-specific path: the
    /// orbital machinery is the same. (Finite-q channels do not exist as
    /// options — there is nothing to refuse.)
    #[test]
    fn stability_analysis_runs_on_a_periodic_gamma_cell() {
        let calculator = calculator();
        let cell =
            crate::periodic::Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
                .expect("cell");
        let molecule = water().with_cell(cell);
        let mut generated = calculator
            .generate_scf_state(&molecule, scf_options())
            .expect("periodic SCF state");
        let analysis =
            stability_from_state(&mut generated, &scf_options(), &StabilityOptions::default())
                .expect("periodic stability");
        eprintln!(
            "stability following periodic water-in-box: stable = {}, channels = {}",
            analysis.stable,
            analysis.reports.len()
        );
        assert!(!analysis.reports.is_empty());
    }
}
