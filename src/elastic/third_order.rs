// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Third- and fourth-order elastic constants (finite-difference higher-order elastic constants), TWO ROUTES
//! for `C⁽³⁾` and one for `C⁽⁴⁾` — [`HighOrderElasticRoute`] says which ran
//! and it travels on every result.
//!
//! * [`HighOrderElasticRoute::Analytic`] (`--toec-route analytic`): the
//!   `2n+1` third derivative on THREE strain legs
//!   ([`crate::response::cubic_force::analytic_third_derivatives_along`] with
//!   [`Slot::Strain`]), no step anywhere in the value. The legs are the six
//!   Strain response strain CPHF solves the production `--elastic` route already runs;
//!   the frozen part is one order-3 six-variable density-Jet pass per
//!   evaluated triple.
//! * [`HighOrderElasticRoute::StressDifferences`] (`--toec-route
//!   stress-differences`, the default): strain second/third central
//!   differences of the ANALYTIC periodic stress — the route described in
//!   the rest of this header, kept as the CROSS GATE of the analytic one
//!   (design §15(a)) and the ONLY route to `C⁽⁴⁾`
//!   (`response::quartic_force::strain_slot_refusal` names what the `2n+2`
//!   assembly is missing for a strain slot).
//!
//! Both routes differentiate the SAME function of six variables — the
//! deformation family `F = 1 + Σ_I ε_I E^{(I)}` applied about the reference
//! cell — so their tensors are comparable component for component. The
//! convention section below is therefore shared by both, and the analytic
//! route is not a licence to relabel anything.
//!
//! # Which route is the more accurate one (measured)
//!
//! The analytic one, and on some components the cross gate can only bound
//! itself. On the ideal rock-salt NaCl Γ fixture the SIX slot orders of
//! `C_123` agree to `2.8e-17` Eh/bohr³ (`3.3e-16` relative) and the two orders
//! of `C_112`/`C_211` to `2.9e-14` — eight independent `2n+1` contractions.
//! The stencil route's own two orderings of that same pair differ by `1.39e-3`
//! at `h = 4e-3` and `1.26e-3` at `h/2`: an `h`-INDEPENDENT bias, against its
//! own `1e-8/h²` noise floor. So `C_112` arbitrates against the analytic value
//! (Richardson ratio 3.750, residual `7.2e-5`) while `C_211` ratios at 4.75
//! and its comparison is REJECTED — not because the analytic value is
//! doubtful, but because the reference is. `tests/analytic_toec.rs` carries
//! the arbitration PER COMPONENT for exactly that reason.
//!
//! # Convention (deliberate, documented — read before comparing to tables)
//!
//! ```text
//!   C⁽³⁾_αβγ  = (1/V₀) ∂³E/∂ε_α∂ε_β∂ε_γ          (Eh/bohr³)
//!   C⁽⁴⁾_αβγδ = (1/V₀) ∂⁴E/∂ε_α∂ε_β∂ε_γ∂ε_δ      (Eh/bohr³)
//! ```
//!
//! with ε the ENGINEERING strain applied additively about the REFERENCE
//! cell (`x(ε) = (1+ε)x₀`, Voigt, shears engineering) and V₀ the reference
//! volume. "Engineering" here is not a second, local convention: every probe
//! is built by [`super::voigt_strain`], which is a thin wrapper over
//! [`crate::response::strain_frame::StrainBasis::Engineering`] — the ONE
//! amplitude map of the crate (`CONV-VOIGT`), shared with `--elastic`, the
//! internal-strain routes and the strain response strain seeds. A tensor-amplitude
//! reading of these constants is 2× per shear index.
//!
//! These are exact energy derivatives, hence FULLY permutation
//! symmetric — but still NOT the Brugger (Lagrangian-strain,
//! `(1/V₀)∂³E/∂η³`) constants of the standard TOEC tables: the ε↔η
//! conversion mixes in lower-order constants and Kronecker bookkeeping and
//! is left to the caller — silently relabelling one convention as the other
//! is exactly the plausible-but-wrong step this header exists to prevent.
//!
//! # The probe transformation (why raw σ is NOT what gets differenced)
//!
//! `periodic_stress` returns `σ(ε) = W/V(ε)` where `W` is the strain virial
//! ABOUT THE STRAINED configuration. Composing a probe `δ` on top of `ε`
//! (`F = (1+δ)(1+ε)`) gives `∂E/∂δ = G·(1+ε)ᵀ` with `G = ∂E/∂F`, so the
//! measured virial is `W = G(1+ε)` — symmetric by ROTATIONAL INVARIANCE
//! (torque balance), not by construction. Differencing raw σ therefore
//! breaks the α↔β permutation symmetry at a pre-stressed reference by
//! O(σ_base + C⁽²⁾) — MEASURED 7.8e-3 Eh/bohr³ on the compressed NaCl
//! fixture before this transformation existed (that first failure is what
//! forced the design). The per-probe closed-form fix:
//!
//! ```text
//!   G(ε)   = V(ε)·σ(ε)·(1+ε)⁻¹
//!   T̃_α(ε) = (1/V₀)·{ G_ii             α diagonal
//!                      ½(G_ij + G_ji)   α an engineering shear }
//! ```
//!
//! `T̃_α = (1/V₀)∂E/∂ε_α` exactly, so stencil differences of `T̃` are exact
//! energy derivatives and permutation symmetry becomes a REAL integrability
//! check on the analytic stress again. An infinitesimal rotation does work
//! against the antisymmetric part of the current virial `G Fᵀ = V σ`.
//! The largest such residual over the probes is reported in hartree.
//! `[experimental]` grade, CLAMPED-ION only, on BOTH routes — and that scope
//! is now a REFUSAL rather than a silence. The analytic route would have to
//! differentiate the internal-strain relaxation a third time; the stencil
//! route would have to relax the positions at every one of its 73 (244) probe
//! points. Neither exists, so `--elastic-relax-ions` together with
//! `--toec`/`--foec` and nothing that owns that flag is a typed
//! `NotImplemented` naming relaxed-ion higher-order elastic constants; with `--elastic` present the flag
//! has an owner and the combined run is allowed, with the higher-order tensor
//! clamped-ion as its report says. The options struct still has no flag to
//! mis-set.
//!
//! # Why differences OF THE STRESS
//!
//! The plan's design: with σ analytic, a third energy derivative needs only
//! a SECOND difference (and a fourth needs a third), so the FD order — and
//! its noise amplification `noise/hⁿ` — drops by one relative to
//! energy-only differencing while every strain leg of the stress is
//! exercised. The flip side is the honest part: any missing strain leg in
//! the analytic stress shows up as a MAXWELL-RELATION violation
//! `C_αβγ ≠ C_βαγ` (a gradient field that is not a gradient), which is
//! measured on every call (`permutation_asymmetry`) and gated in the tests —
//! the stress-gap class of bug cannot hide here.
//!
//! Probe points are shared through an integer-keyed stress cache (the
//! `(β,β)` stencil reuses the `(β,γ)` corners' axis points and the base
//! stress), so a full C⁽³⁾ costs 73 stress evaluations; the C⁽⁴⁾ count is
//! recorded in its result.

use std::collections::HashMap;

use super::{FALLBACK_FD_STRESS_STEP, strained_molecule, voigt_strain};
use crate::calculator::{GxtbCalculator, periodic_deformation_stress};
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::response::cubic_force::{AnalyticCubicOptions, analytic_third_derivatives_along};
use crate::response::perturbation::Provenance;
use crate::response::quartic_force::Slot;

/// The default strain amplitude per stencil unit of
/// [`HighOrderElasticRoute::StressDifferences`] — larger than the
/// second-order default (1e-3) on purpose: a second difference divides the
/// ~1e-8 Eh/bohr³ stress plateau noise by `h²` (1e-2 at h = 1e-3, swamping
/// |C⁽³⁾| ~ 3e-2; 6e-4 at 4e-3, comfortably below), while the O(h²)
/// truncation stays small for the gate fixtures. The fourth-order third
/// difference divides by `h³` and leans on this choice even harder.
pub const DEFAULT_HIGH_ORDER_STRAIN_STEP: f64 = 4.0e-3;

/// Which route produced a [`ThirdOrderElasticConstants`] /
/// [`FourthOrderElasticConstants`] tensor (module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HighOrderElasticRoute {
    /// The `2n+1` third derivative on three STRAIN legs — no strain step, no
    /// truncation error. Third order only.
    Analytic,
    /// Strain second/third central differences of the analytic periodic
    /// stress (the cross gate, and the only route to `C⁽⁴⁾`).
    StressDifferences {
        /// The strain amplitude per stencil unit (dimensionless).
        step: f64,
    },
}

impl HighOrderElasticRoute {
    /// A one-line description for reports.
    pub fn label(self) -> String {
        match self {
            Self::Analytic => "analytic (2n+1 on six strain CPHF legs, no strain step)".to_string(),
            Self::StressDifferences { step } => format!(
                "central differences of the symmetric probe T = (1/V0) dE/de built from the \
                 analytic periodic stress, step {step:.1e}"
            ),
        }
    }

    /// The strain step of the difference route, `None` for the analytic one.
    pub fn step(self) -> Option<f64> {
        match self {
            Self::Analytic => None,
            Self::StressDifferences { step } => Some(step),
        }
    }

    /// The CLI / Python spelling (`analytic`, `stress-differences`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Analytic => "analytic",
            Self::StressDifferences { .. } => "stress-differences",
        }
    }
}

/// Options for [`third_order_elastic_constants`] /
/// [`fourth_order_elastic_constants`].
#[derive(Clone, Debug, Default)]
pub struct ThirdOrderElasticOptions {
    /// Which route to take. Default
    /// [`HighOrderElasticRoute::StressDifferences`] at
    /// [`DEFAULT_HIGH_ORDER_STRAIN_STEP`] — the step lives INSIDE the route
    /// so an analytic run cannot carry a step that configures nothing.
    pub route: HighOrderElasticRoute,
    /// The response solver of the strain legs (analytic route only).
    pub solver: crate::response::ResponseSolverConfig,
    /// The assembly policy (analytic route only; unconverged legs refuse by
    /// default).
    pub assembly: crate::response::assembly_2np1::AssemblyOptions,
}

impl Default for HighOrderElasticRoute {
    fn default() -> Self {
        Self::StressDifferences {
            step: DEFAULT_HIGH_ORDER_STRAIN_STEP,
        }
    }
}

impl ThirdOrderElasticOptions {
    /// The strain step the difference route will use, or `None` on the
    /// analytic route.
    pub fn strain_step(&self) -> Option<f64> {
        self.route.step()
    }
}

/// Result of [`third_order_elastic_constants`]. `voigt[α][β][γ]` in
/// Eh/bohr³; exactly symmetric in `(β, γ)` by stencil construction, NOT
/// symmetrized over the `α` swaps — that honesty is the point:
/// `permutation_asymmetry` records the worst Maxwell-relation violation the
/// α swaps expose, and the gates assert on it instead of averaging it away.
#[derive(Clone, Debug)]
pub struct ThirdOrderElasticConstants {
    /// `C⁽³⁾_αβγ` (Eh/bohr³).
    pub voigt: [[[f64; 6]; 6]; 6],
    /// Worst `|C_αβγ − C_(perm)|` over all index permutations (Eh/bohr³).
    ///
    /// On the ANALYTIC route every one of the 216 ordered triples is a
    /// separate `2n+1` assembly, so this is the worst disagreement between
    /// two INDEPENDENT assemblies of the same constant — not a stencil
    /// artefact and not a symmetrization residual.
    pub permutation_asymmetry: f64,
    /// Stress evaluations performed (cache-deduplicated) — cost visibility.
    /// `0` on the analytic route, which evaluates no stress.
    pub stress_evaluations: usize,
    /// Largest absolute off-diagonal entry of `V(σ − σᵀ)` over all probes (Eh).
    /// This is the work conjugate to a rigid rotation in the current configuration.
    /// The analytic route has no stress probes and returns `None`.
    pub rotational_residual: Option<f64>,
    /// Which route produced the tensor.
    pub route: HighOrderElasticRoute,
    /// `2n+1` assemblies performed (analytic route); `0` on the difference
    /// route.
    pub frozen_evaluations: usize,
    /// Strain CPHF solves (analytic route); `0` on the difference route.
    pub solve_count: usize,
    /// Every response solve behind the tensor converged (design §2.2).
    /// The stress-difference route rejects a probe whose SCF did not converge.
    pub converged: bool,
    /// The `WARNING [...]` lines the route emitted.
    pub warnings: Vec<String>,
    /// `FiniteDifference { step }` on the difference route;
    /// [`Provenance::Analytic`] on the analytic one (the strain legs carry no
    /// finite-difference row), or its unconverged marker.
    pub provenance: Provenance,
}

/// Result of [`fourth_order_elastic_constants`]; same conventions one order
/// up. Boxed: 1296 entries.
#[derive(Clone, Debug)]
pub struct FourthOrderElasticConstants {
    /// `C⁽⁴⁾_αβγδ` (Eh/bohr³).
    pub voigt: Box<[[[[f64; 6]; 6]; 6]; 6]>,
    /// Worst permutation violation (Eh/bohr³).
    pub permutation_asymmetry: f64,
    /// Stress evaluations performed.
    pub stress_evaluations: usize,
    /// Worst angular-work residual of the current virial over all probes (Eh) — see the
    /// third-order sibling.
    pub rotational_residual: Option<f64>,
    /// Which route produced the tensor. Always
    /// [`HighOrderElasticRoute::StressDifferences`] today: the FULL analytic
    /// fourth-order tensor is a typed refusal on COST
    /// ([`analytic_fourth_order_elastic_constants`], the heavy-gate backlog), while the
    /// analytic COMPONENTS are reachable since analytic fourth-order elastic constants through
    /// [`analytic_fourth_order_components`], which does not return this
    /// struct.
    pub route: HighOrderElasticRoute,
    /// [`Provenance::FiniteDifference`] with the stencil's step.
    pub provenance: Provenance,
}

/// Lazily evaluated PROBE VALUES `T̃_α(ε) = (1/V₀)∂E/∂ε_α` on the integer
/// strain grid `ε = h·Σ_c key[c]·e_c` (the module-header transformation of
/// the analytic stress), deduplicated so shared stencil corners are paid for
/// once. `torque_residual` accumulates the largest angular-work residual.
struct StressCache<'a> {
    calculator: &'a GxtbCalculator,
    reference: &'a Molecule,
    scf: &'a GeneratedScfOptions,
    step: f64,
    reference_volume: f64,
    values: HashMap<[i32; 6], [f64; 6]>,
    torque_residual: f64,
}

/// Inverse of a deformation `1+ε` (closed form; a non-positive determinant
/// is a typed error, never a panic). Returns `(inverse, det)`.
fn invert_deformation(f: &[[f64; 3]; 3]) -> Result<([[f64; 3]; 3], f64)> {
    let det = f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1])
        - f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0])
        + f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0]);
    if !(det > 0.0 && det.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "deformation 1+ε has non-positive determinant {det} — strain out of range"
        )));
    }
    let mut inverse = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = ((i + 1) % 3, (i + 2) % 3);
            let (c, d) = ((j + 1) % 3, (j + 2) % 3);
            // adj(F)ᵀ entry lands directly in the inverse's (j, i) slot.
            inverse[j][i] = (f[a][c] * f[b][d] - f[a][d] * f[b][c]) / det;
        }
    }
    Ok((inverse, det))
}

/// Pull the current stress back to its reference energy derivative while
/// measuring angular work in the current frame. For W = V sigma = G F^T,
/// a left rotation delta F = Omega F has delta E = W : Omega.
fn reference_stress_and_angular_work(
    stress: &[[f64; 3]; 3],
    deformation: &[[f64; 3]; 3],
    reference_volume: f64,
) -> Result<([f64; 6], [f64; 3])> {
    let (inverse, det) = invert_deformation(deformation)?;
    let volume = det * reference_volume;
    let piola: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| det * (0..3).map(|k| stress[i][k] * inverse[j][k]).sum::<f64>())
    });
    let angular_work =
        [(2, 1), (0, 2), (1, 0)].map(|(i, j)| volume * (stress[i][j] - stress[j][i]));
    let voigt = [
        piola[0][0],
        piola[1][1],
        piola[2][2],
        0.5 * (piola[1][2] + piola[2][1]),
        0.5 * (piola[0][2] + piola[2][0]),
        0.5 * (piola[0][1] + piola[1][0]),
    ];
    if !voigt.iter().chain(&angular_work).all(|v| v.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "non-finite reference stress or angular work".into(),
        ));
    }
    Ok((voigt, angular_work))
}

impl<'a> StressCache<'a> {
    fn new(
        calculator: &'a GxtbCalculator,
        reference: &'a Molecule,
        scf: &'a GeneratedScfOptions,
        step: f64,
    ) -> Self {
        Self {
            calculator,
            reference,
            // Preserve the caller's electronic construction across the stencil.
            scf,
            step,
            reference_volume: reference
                .cell()
                .expect("validated periodic reference")
                .volume(),
            values: HashMap::new(),
            torque_residual: 0.0,
        }
    }
    fn get(&mut self, key: [i32; 6]) -> Result<[f64; 6]> {
        if let Some(value) = self.values.get(&key) {
            return Ok(*value);
        }
        let mut strain = [[0.0f64; 3]; 3];
        for (component, &count) in key.iter().enumerate() {
            if count != 0 {
                let piece = voigt_strain(component, count as f64 * self.step)?;
                for row in 0..3 {
                    for column in 0..3 {
                        strain[row][column] += piece[row][column];
                    }
                }
            }
        }
        let probe = strained_molecule(self.reference, &strain)?;
        let stress =
            periodic_deformation_stress(self.calculator, &probe, self.scf, FALLBACK_FD_STRESS_STEP)
                .map_err(|error| {
                    crate::calculator::probe_error(
                        error,
                        &format!("higher-order elastic stress probe {key:?}"),
                    )
                })?;
        let mut deformation = strain;
        for (axis, row) in deformation.iter_mut().enumerate() {
            row[axis] += 1.0;
        }
        let (voigt, angular_work) =
            reference_stress_and_angular_work(&stress, &deformation, self.reference_volume)?;
        for torque in angular_work {
            self.torque_residual = self.torque_residual.max(torque.abs());
        }
        self.values.insert(key, voigt);
        Ok(voigt)
    }
}

/// The difference route's guards, and the step it will use.
///
/// The step is read off the ROUTE, so an analytic request cannot reach the
/// stencil at all — the mismatch is a typed error here rather than a silent
/// default (`--toec-step` with `--toec-route analytic` is refused at the CLI
/// for the same reason, exactly as `--cubic-fc-step` is).
fn validate(molecule: &Molecule, options: &ThirdOrderElasticOptions) -> Result<f64> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "higher-order elastic constants require a periodic input (a cell)".to_string(),
        ));
    }
    let Some(h) = options.route.step() else {
        return Err(GxtbError::InvalidInput(
            "the stress-difference stencil was asked for a strain step by an options struct \
             whose route is ANALYTIC — the two routes are selected by `route`, and a step \
             belongs only to HighOrderElasticRoute::StressDifferences"
                .to_string(),
        ));
    };
    if !(h.is_finite() && h > 0.0 && h < 0.05) {
        return Err(GxtbError::InvalidInput(format!(
            "third/fourth-order strain step must satisfy 0 < h < 0.05, got {h}"
        )));
    }
    Ok(h)
}

fn unit(component: usize, count: i32) -> [i32; 6] {
    let mut key = [0i32; 6];
    key[component] = count;
    key
}

/// One `∂²T̃/∂ε_β∂ε_γ` Voigt column via the shared cache.
fn third_order_column(
    cache: &mut StressCache<'_>,
    h: f64,
    beta: usize,
    gamma: usize,
) -> Result<[f64; 6]> {
    if beta == gamma {
        let plus = cache.get(unit(beta, 1))?;
        let base = cache.get([0; 6])?;
        let minus = cache.get(unit(beta, -1))?;
        Ok(std::array::from_fn(|alpha| {
            (plus[alpha] - 2.0 * base[alpha] + minus[alpha]) / (h * h)
        }))
    } else {
        let mut corner = |sign_beta: i32, sign_gamma: i32| -> Result<[f64; 6]> {
            let mut key = [0i32; 6];
            key[beta] = sign_beta;
            key[gamma] = sign_gamma;
            cache.get(key)
        };
        let pp = corner(1, 1)?;
        let pm = corner(1, -1)?;
        let mp = corner(-1, 1)?;
        let mm = corner(-1, -1)?;
        Ok(std::array::from_fn(|alpha| {
            (pp[alpha] - pm[alpha] - mp[alpha] + mm[alpha]) / (4.0 * h * h)
        }))
    }
}

/// `C⁽³⁾_αβγ = (1/V₀) ∂³E/∂ε_α∂ε_β∂ε_γ` by central second differences of the
/// SYMMETRIC probe `T̃ = (1/V₀)∂E/∂ε` (the module header's transformation of
/// the analytic stress — raw-σ differencing is NOT what happens here). 73
/// cached stress evaluations for the full tensor.
pub fn third_order_elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
) -> Result<ThirdOrderElasticConstants> {
    let h = validate(molecule, options)?;
    let mut cache = StressCache::new(calculator, molecule, scf_options, h);

    let mut voigt = [[[0.0f64; 6]; 6]; 6];
    for beta in 0..6 {
        for gamma in beta..6 {
            let column = third_order_column(&mut cache, h, beta, gamma)?;
            for (alpha, &value) in column.iter().enumerate() {
                // (β, γ) symmetry is exact by stencil — writing both slots is
                // bookkeeping, not symmetrization; the α swaps stay honest.
                voigt[alpha][beta][gamma] = value;
                voigt[alpha][gamma][beta] = value;
            }
        }
    }

    let mut asymmetry = 0.0f64;
    for alpha in 0..6 {
        for beta in 0..6 {
            for gamma in 0..6 {
                let value = voigt[alpha][beta][gamma];
                for permuted in [voigt[beta][alpha][gamma], voigt[gamma][beta][alpha]] {
                    let delta = (value - permuted).abs();
                    if !(delta <= asymmetry) {
                        asymmetry = delta;
                    }
                }
            }
        }
    }
    if !asymmetry.is_finite() {
        return Err(GxtbError::InvalidInput(
            "non-finite third-order permutation asymmetry".to_string(),
        ));
    }

    Ok(ThirdOrderElasticConstants {
        voigt,
        permutation_asymmetry: asymmetry,
        stress_evaluations: cache.values.len(),
        rotational_residual: Some(cache.torque_residual),
        route: HighOrderElasticRoute::StressDifferences { step: h },
        frozen_evaluations: 0,
        solve_count: 0,
        converged: true,
        warnings: Vec::new(),
        provenance: Provenance::FiniteDifference { step: h },
    })
}

/// The ANALYTIC `C⁽³⁾_αβγ = (1/V₀) ∂³E/∂ε_α∂ε_β∂ε_γ`: the `2n+1` third
/// derivative on three STRAIN legs, with NO strain step anywhere in the value.
///
/// # What is evaluated, and why all 216 ordered triples
///
/// The `2n+1` assembly is written in the NON-symmetric slot order, so
/// `(α, β, γ)` and `(β, α, γ)` are two INDEPENDENT contractions of the same
/// exact constant. Filling the tensor from the 56 canonical `α ≤ β ≤ γ`
/// triples and scattering would make `permutation_asymmetry` identically
/// zero — a number that measures nothing. Every one of the `6³ = 216` ordered
/// triples is therefore assembled on its own, `voigt[α][β][γ]` is ITS value,
/// and the permutation measure is the same formula the stress-difference
/// route reports. That is 216 frozen-functional passes against the
/// difference route's 73 stress SCFs; the per-triple cost is in
/// `frozen_evaluations` and the report prints it.
///
/// # Units and convention
///
/// Identical to the difference route's (module header): ENGINEERING Voigt
/// amplitudes about the reference cell, `Eh/bohr³` after the `1/V₀`. The
/// strain slots seed the SAME `CONV-VOIGT` amplitude map, so the two tensors
/// are comparable entry for entry — which is what the cross gate holds them
/// to.
///
/// # Errors
/// Molecular input; an open shell, a configuration the strain response strain carriers
/// refuse, or an unconverged leg — all typed, all naming their stage
/// (`response::cubic_force::analytic_third_derivatives_along`).
pub fn analytic_third_order_elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
) -> Result<ThirdOrderElasticConstants> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "higher-order elastic constants require a periodic input (a cell)".to_string(),
        )
    })?;
    let reference_volume = cell.volume();
    let cubic_options = AnalyticCubicOptions {
        solver: options.solver,
        assembly: options.assembly,
        permutation_samples: 0,
        leading_coordinates: None,
        // OFF, and not by inheriting the default. The pair-overlap cache is
        // keyed on the ordered PATTERN pair, and every triple built below is
        // `Slot::Strain`, which has no pattern-table identity to key on. A
        // 512 MiB budget here would be a reservation nothing could ever hit.
        pair_overlap_cache_mib: 0,
    };
    let mut triples: Vec<[Slot; 3]> = Vec::with_capacity(216);
    for alpha in 0..6 {
        for beta in 0..6 {
            for gamma in 0..6 {
                triples.push([Slot::Strain(alpha), Slot::Strain(beta), Slot::Strain(gamma)]);
            }
        }
    }
    let mixed = analytic_third_derivatives_along(
        calculator,
        molecule,
        scf_options,
        &cubic_options,
        &[],
        &triples,
    )?;
    let scale = 1.0 / reference_volume;
    // The engine returns the triples it was given, in request order; reading
    // the Voigt indices back off them (rather than re-deriving the loop
    // nesting) keeps the scatter honest if the request order ever changes.
    let index = |slot: Slot| match slot {
        Slot::Strain(component) => Ok(component),
        other => Err(GxtbError::InvalidInput(format!(
            "the analytic TOEC engine returned a non-strain slot {other:?}"
        ))),
    };
    let mut voigt = [[[0.0f64; 6]; 6]; 6];
    for (triple, value) in mixed.triples.iter().zip(mixed.values.iter()) {
        voigt[index(triple[0])?][index(triple[1])?][index(triple[2])?] = value * scale;
    }
    // The SAME measure the difference route reports, on a tensor in which no
    // entry was copied from another: a Maxwell/permutation violation here is
    // a disagreement between two independent 2n+1 assemblies.
    let mut asymmetry = 0.0f64;
    for alpha in 0..6 {
        for beta in 0..6 {
            for gamma in 0..6 {
                let value = voigt[alpha][beta][gamma];
                for permuted in [voigt[beta][alpha][gamma], voigt[gamma][beta][alpha]] {
                    let delta = (value - permuted).abs();
                    if !(delta <= asymmetry) {
                        asymmetry = delta;
                    }
                }
            }
        }
    }
    if !asymmetry.is_finite() {
        return Err(GxtbError::InvalidInput(
            "non-finite analytic third-order permutation asymmetry".to_string(),
        ));
    }
    Ok(ThirdOrderElasticConstants {
        voigt,
        permutation_asymmetry: asymmetry,
        stress_evaluations: 0,
        rotational_residual: None,
        route: HighOrderElasticRoute::Analytic,
        frozen_evaluations: mixed.values.len(),
        solve_count: mixed.leg_solves,
        converged: mixed.converged,
        warnings: mixed.warnings,
        provenance: mixed.provenance,
    })
}

/// A SUBSET of the ANALYTIC `C⁽³⁾` components, the analytic counterpart of
/// [`third_order_components`].
///
/// The full analytic tensor is 216 `2n+1` assemblies, each one an order-3
/// six-variable frozen-functional pass; the cheap always-on gates need two of
/// them (a Maxwell pair `C_112` vs `C_211`, which on this route is the
/// disagreement of two INDEPENDENT assemblies of the same constant). Every
/// component here is bit-identical to the same entry of the full tensor: the
/// same engine, the same slot order, the same legs.
///
/// Returns the requested values (Eh/bohr³) alongside the run's provenance and
/// convergence verdict.
///
/// # Errors
/// A Voigt index outside `0..6`; everything
/// [`analytic_third_order_elastic_constants`] refuses.
pub fn analytic_third_order_components(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
    components: &[[usize; 3]],
) -> Result<(Vec<f64>, Provenance, bool)> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "higher-order elastic constants require a periodic input (a cell)".to_string(),
        )
    })?;
    let scale = 1.0 / cell.volume();
    for component in components {
        if component.iter().any(|&index| index >= 6) {
            return Err(GxtbError::InvalidInput(format!(
                "Voigt component out of range in {component:?}"
            )));
        }
    }
    let triples: Vec<[Slot; 3]> = components
        .iter()
        .map(|[a, b, c]| [Slot::Strain(*a), Slot::Strain(*b), Slot::Strain(*c)])
        .collect();
    let mixed = analytic_third_derivatives_along(
        calculator,
        molecule,
        scf_options,
        &AnalyticCubicOptions {
            solver: options.solver,
            assembly: options.assembly,
            permutation_samples: 0,
            leading_coordinates: None,
            // Off for the same reason as the full-tensor route above: these
            // are `Slot::Strain` triples, which the cache cannot key on.
            pair_overlap_cache_mib: 0,
        },
        &[],
        &triples,
    )?;
    Ok((
        mixed.values.iter().map(|value| value * scale).collect(),
        mixed.provenance,
        mixed.converged,
    ))
}

/// A SUBSET of the ANALYTIC `C⁽⁴⁾` components `(α, β, γ, δ)` through the
/// `2n+2` engine with four `Slot::Strain` slots — the deliverable of stage
/// Analytic fourth-order elastic constants, and the entry point every gate uses.
///
/// # Why a SUBSET is the entry point and the full tensor is not
///
/// `C⁽⁴⁾` has 1296 ordered (126 unordered) Voigt quadruples, and the `2n+2`
/// machinery per distinct strain PAIR is two frozen-kernel Jet calls at
/// 25–28 s each on the two-atom NaCl Γ fixture (measured twice at different
/// machine loads, design §12 (the heavy-gate backlog) entry 6) plus a second-order CPHF solve, on
/// top of a four-direction Route-A frozen quadruple. The full tensor is out of
/// reach on that fixture by the same arithmetic that priced `C⁽³⁾`, and is not
/// to be run. A caller who wants the whole thing asks for the whole thing
/// component by component and pays for it explicitly.
///
/// Every component here is bit-identical to the same entry of any larger
/// request: the same engine, the same slot order, the same legs.
///
/// # The convention, end to end
///
/// `Slot::Strain(voigt)` is a `CONV-VOIGT` ENGINEERING amplitude — the shear
/// weight lives inside `StrainBasis::tensor_from_voigt`, which is what
/// `response::quartic_force::slot_direction` seeds, what
/// `strain_response::strain_legs_on_propagator` solves and what the AO
/// `S^{(ε_I)}` table is read in. The raw-component identity
/// `PerturbationId::Strain { a, b }` is NOT on this path; routing through it
/// is where a factor of two reaches `C_44`.
///
/// Returns the requested values (Eh/bohr³) alongside the run's provenance and
/// convergence verdict, exactly as [`analytic_third_order_components`] does.
///
/// # Errors
/// A Voigt index outside `0..6`; a molecule (strain needs a cell); an
/// open-shell cell; everything the `2n+2` engine refuses.
pub fn analytic_fourth_order_components(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
    components: &[[usize; 4]],
) -> Result<(Vec<f64>, Provenance, bool)> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "higher-order elastic constants require a periodic input (a cell)".to_string(),
        )
    })?;
    let scale = 1.0 / cell.volume();
    for component in components {
        if component.iter().any(|&index| index >= 6) {
            return Err(GxtbError::InvalidInput(format!(
                "Voigt component out of range in {component:?}"
            )));
        }
    }
    let quadruples: Vec<[Slot; 4]> = components
        .iter()
        .map(|[a, b, c, d]| {
            [
                Slot::Strain(*a),
                Slot::Strain(*b),
                Slot::Strain(*c),
                Slot::Strain(*d),
            ]
        })
        .collect();
    let mixed = crate::response::quartic_force::analytic_fourth_derivatives_along(
        calculator,
        molecule,
        scf_options,
        &crate::response::quartic_force::AnalyticQuarticOptions {
            solver: options.solver,
            assembly: options.assembly,
        },
        &[],
        &quadruples,
    )?;
    Ok((
        mixed.values.iter().map(|value| value * scale).collect(),
        mixed.provenance,
        mixed.converged,
    ))
}

/// The FULL analytic `C⁽⁴⁾` (analytic fourth-order elastic constants, the full tensor):
/// the `2n+2` engine over the 126 unordered Voigt quadruples in ONE call, so
/// the 21 distinct strain pairs are solved once (the engine deduplicates the
/// pairs a request touches), and the permutation asymmetry MEASURED on
/// independently assembled orderings rather than imposed.
///
/// # The budget, stated rather than hidden
///
/// This is the heavy-gate backlog entry-6 object: per strain pair two frozen-kernel Jet
/// calls at 25–28 s each on the two-atom NaCl Γ fixture plus a second-order
/// strain CPHF solve, and per quadruple a four-direction Route-A frozen pass
/// on a cell. It used to be a typed COST refusal so that nobody could call it
/// by accident; it is a computation now because the user made the analytic
/// `C⁽⁴⁾` a v0.4.0 requirement, and the cost is measured by the heavy gate
/// (`tests/analytic_foec.rs`) and recorded in design §12 (the heavy-gate backlog) instead of being
/// the reason to refuse. A caller who wants a few components still has
/// [`analytic_fourth_order_components`], the same engine at a fraction of the
/// price.
///
/// # What is symmetrized, and what is measured
///
/// `C⁽⁴⁾` is a fourth energy derivative and symmetric in its four indices;
/// the assembly is written in the non-symmetric slot order, so ONE ordering
/// per unordered quadruple (`α ≤ β ≤ γ ≤ δ`) is computed and scattered to
/// every permutation. The permutation asymmetry is then measured on a
/// second, INDEPENDENT contraction of a set of reversed orderings — every
/// quadruple whose indices are not all equal contributes its reversed order
/// — and reported as the largest difference. That is the same
/// assert-not-symmetrize policy `analytic_third_order_elastic_constants`
/// keeps, priced at a second sweep over the same (already solved) pairs.
///
/// # Errors
/// A molecule (strain needs a cell); everything
/// [`analytic_fourth_order_components`] refuses.
pub fn analytic_fourth_order_elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
) -> Result<FourthOrderElasticConstants> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "higher-order elastic constants require a periodic input (a cell)".to_string(),
        ));
    }
    // The 126 unordered quadruples, ascending, plus the reversed order of
    // every quadruple that has a distinct reversed order — the asymmetry
    // probes — in one request, so the pairs are solved once for both.
    let mut ordered: Vec<[usize; 4]> = Vec::with_capacity(126);
    for a in 0..6 {
        for b in a..6 {
            for c in b..6 {
                for d in c..6 {
                    ordered.push([a, b, c, d]);
                }
            }
        }
    }
    let probes: Vec<[usize; 4]> = ordered
        .iter()
        .filter(|q| q[0] != q[3])
        .map(|q| [q[3], q[2], q[1], q[0]])
        .collect();
    let mut request = ordered.clone();
    request.extend(probes.iter().copied());
    let (values, provenance, converged) =
        analytic_fourth_order_components(calculator, molecule, scf_options, options, &request)?;
    let mut voigt = Box::new([[[[0.0f64; 6]; 6]; 6]; 6]);
    for (quadruple, value) in ordered.iter().zip(values.iter()) {
        // Every permutation of the unordered quadruple receives the one
        // computed ordering.
        let [a, b, c, d] = *quadruple;
        let indices = [a, b, c, d];
        let mut perms: Vec<[usize; 4]> = Vec::new();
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
                    perms.push([indices[i], indices[j], indices[k], indices[l]]);
                }
            }
        }
        for [p, q, r, s] in perms {
            voigt[p][q][r][s] = *value;
        }
    }
    let mut asymmetry = 0.0f64;
    for (probe, value) in probes.iter().zip(values[ordered.len()..].iter()) {
        let [p, q, r, s] = *probe;
        asymmetry = asymmetry.max((voigt[p][q][r][s] - value).abs());
    }
    let _ = converged;
    Ok(FourthOrderElasticConstants {
        voigt,
        permutation_asymmetry: asymmetry,
        stress_evaluations: 0,
        rotational_residual: None,
        route: HighOrderElasticRoute::Analytic,
        provenance,
    })
}

/// A SUBSET of `C⁽³⁾` components `(α, β, γ)` through the same cache and
/// stencils — the cheap always-on gates use this (a Maxwell spot pair costs
/// 7 stress evaluations instead of the full tensor's 73). Returns the
/// component values and the torque residual over the probes used.
pub fn third_order_components(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
    components: &[[usize; 3]],
) -> Result<(Vec<f64>, f64)> {
    let h = validate(molecule, options)?;
    for component in components {
        if component.iter().any(|&index| index >= 6) {
            return Err(GxtbError::InvalidInput(format!(
                "Voigt component out of range in {component:?}"
            )));
        }
    }
    let mut cache = StressCache::new(calculator, molecule, scf_options, h);
    let values = third_order_components_from_cache(&mut cache, components)?;
    Ok((values, cache.torque_residual))
}

fn third_order_components_from_cache(
    cache: &mut StressCache<'_>,
    components: &[[usize; 3]],
) -> Result<Vec<f64>> {
    let h = cache.step;
    components.iter().map(|&[alpha, beta, gamma]| {
        Ok(third_order_column(cache, h, beta, gamma)?[alpha])
    }).collect()
}

/// The `C⁽⁴⁾` COLUMN `(α = 0..6)` of one `(β, γ, δ)` from the third-difference
/// stencils — the body of the full-tensor loop, extracted verbatim so a
/// SUBSET request ([`fourth_order_components`]) runs the same arithmetic on
/// the same cache and cannot drift from the tensor.
fn fourth_order_column(
    cache: &mut StressCache<'_>,
    h: f64,
    beta: usize,
    gamma: usize,
    delta_index: usize,
) -> Result<[f64; 6]> {
    Ok(if beta == gamma && gamma == delta_index {
        // ∂³/∂ε_β³: the 5-point antisymmetric stencil.
        let p2 = cache.get(unit(beta, 2))?;
        let p1 = cache.get(unit(beta, 1))?;
        let m1 = cache.get(unit(beta, -1))?;
        let m2 = cache.get(unit(beta, -2))?;
        std::array::from_fn(|alpha| {
            (p2[alpha] - 2.0 * p1[alpha] + 2.0 * m1[alpha] - m2[alpha]) / (2.0 * h * h * h)
        })
    } else if beta == gamma || gamma == delta_index || beta == delta_index {
        // ∂²/∂ε_r² ∂/∂ε_s with r the repeated index: the second difference
        // along r, centrally differenced along s.
        //
        // The full-tensor loop enumerates β ≤ γ ≤ δ, so there `beta ==
        // delta_index` forces β = γ = δ and the third arm below is
        // unreachable; a SUBSET caller may name an unordered triple in any
        // order, which is exactly why the arm is written out rather than left
        // as an `unreachable!`. `single != repeated` holds in every arm (all
        // three equal is handled above), which is what lets `point` write
        // `key[single]` and `key[repeated]` independently.
        let (repeated, single) = if beta == gamma {
            (beta, delta_index)
        } else if gamma == delta_index {
            (gamma, beta)
        } else {
            (beta, gamma)
        };
        let mut point = |sign_single: i32, count_repeated: i32| -> Result<[f64; 6]> {
            let mut key = [0i32; 6];
            key[single] = sign_single;
            key[repeated] += count_repeated;
            cache.get(key)
        };
        let pp = point(1, 1)?;
        let p0 = point(1, 0)?;
        let pm = point(1, -1)?;
        let mp = point(-1, 1)?;
        let m0 = point(-1, 0)?;
        let mm = point(-1, -1)?;
        std::array::from_fn(|alpha| {
            ((pp[alpha] - 2.0 * p0[alpha] + pm[alpha]) - (mp[alpha] - 2.0 * m0[alpha] + mm[alpha]))
                / (2.0 * h * h * h)
        })
    } else {
        // Three distinct axes: the 8-corner stencil.
        let mut total = [0.0f64; 6];
        for sign_beta in [1i32, -1] {
            for sign_gamma in [1i32, -1] {
                for sign_delta in [1i32, -1] {
                    let mut key = [0i32; 6];
                    key[beta] = sign_beta;
                    key[gamma] = sign_gamma;
                    key[delta_index] = sign_delta;
                    let corner = cache.get(key)?;
                    let weight = (sign_beta * sign_gamma * sign_delta) as f64;
                    for alpha in 0..6 {
                        total[alpha] += weight * corner[alpha];
                    }
                }
            }
        }
        std::array::from_fn(|alpha| total[alpha] / (8.0 * h * h * h))
    })
}

/// A SUBSET of `C⁽⁴⁾` components `(α, β, γ, δ)` through the same cache and
/// stencils as the full tensor — the stencil-route counterpart of
/// [`analytic_fourth_order_components`], and the REFERENCE the analytic gate
/// is arbitrated against.
///
/// A pure-axis component `C_αβββ` costs FOUR stress evaluations against the
/// full tensor's 244, which is what makes a cross-route gate affordable at
/// two step sizes. Returns the component values (Eh/bohr³) and the worst
/// torque residual over the probes used.
///
/// # Errors
/// A Voigt index outside `0..6`; everything [`fourth_order_elastic_constants`]
/// refuses.
pub fn fourth_order_components(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
    components: &[[usize; 4]],
) -> Result<(Vec<f64>, f64)> {
    let h = validate(molecule, options)?;
    for component in components {
        if component.iter().any(|&index| index >= 6) {
            return Err(GxtbError::InvalidInput(format!(
                "Voigt component out of range in {component:?}"
            )));
        }
    }
    let mut cache = StressCache::new(calculator, molecule, scf_options, h);
    let values = fourth_order_components_from_cache(&mut cache, components)?;
    Ok((values, cache.torque_residual))
}

fn fourth_order_components_from_cache(
    cache: &mut StressCache<'_>,
    components: &[[usize; 4]],
) -> Result<Vec<f64>> {
    let h = cache.step;
    components.iter().map(|&[alpha, beta, gamma, delta_index]| {
        Ok(fourth_order_column(cache, h, beta, gamma, delta_index)?[alpha])
    }).collect()
}

/// `C⁽⁴⁾_αβγδ = (1/V₀) ∂⁴E/∂ε_α∂ε_β∂ε_γ∂ε_δ` by central third differences of
/// the SYMMETRIC probe `T̃ = (1/V₀)∂E/∂ε` (the module header's transformation
/// of the analytic stress — raw-σ differencing is NOT what happens here, at
/// any order). 244 stress evaluations for the full tensor through the
/// shared cache — say so before starting anything expensive on a big cell.
/// (Counted from the stencils, not estimated: 24 pure-axis points `±1, ±2`
/// on 6 axes, 60 two-axis corners shared by the `(r,r,s)`/`(s,s,r)` pairs,
/// and 160 three-axis corners on the 20 distinct triples. The base point
/// `ε = 0` never enters a third difference, so unlike `C⁽³⁾` it is not
/// evaluated.)
pub fn fourth_order_elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
) -> Result<FourthOrderElasticConstants> {
    let h = validate(molecule, options)?;
    let mut cache = StressCache::new(calculator, molecule, scf_options, h);

    let mut voigt = Box::new([[[[0.0f64; 6]; 6]; 6]; 6]);
    for beta in 0..6 {
        for gamma in beta..6 {
            for delta_index in gamma..6 {
                let column: [f64; 6] =
                    fourth_order_column(&mut cache, h, beta, gamma, delta_index)?;
                // All (β, γ, δ) orderings share the stencil value exactly.
                let orderings = [
                    [beta, gamma, delta_index],
                    [beta, delta_index, gamma],
                    [gamma, beta, delta_index],
                    [gamma, delta_index, beta],
                    [delta_index, beta, gamma],
                    [delta_index, gamma, beta],
                ];
                for (alpha, &value) in column.iter().enumerate() {
                    for ordering in orderings {
                        voigt[alpha][ordering[0]][ordering[1]][ordering[2]] = value;
                    }
                }
            }
        }
    }

    let mut asymmetry = 0.0f64;
    for alpha in 0..6 {
        for beta in 0..6 {
            for gamma in 0..6 {
                for delta_index in 0..6 {
                    let value = voigt[alpha][beta][gamma][delta_index];
                    for permuted in [
                        voigt[beta][alpha][gamma][delta_index],
                        voigt[gamma][beta][alpha][delta_index],
                        voigt[delta_index][beta][gamma][alpha],
                    ] {
                        let deviation = (value - permuted).abs();
                        if !(deviation <= asymmetry) {
                            asymmetry = deviation;
                        }
                    }
                }
            }
        }
    }
    if !asymmetry.is_finite() {
        return Err(GxtbError::InvalidInput(
            "non-finite fourth-order permutation asymmetry".to_string(),
        ));
    }

    Ok(FourthOrderElasticConstants {
        voigt,
        permutation_asymmetry: asymmetry,
        stress_evaluations: cache.values.len(),
        rotational_residual: Some(cache.torque_residual),
        route: HighOrderElasticRoute::StressDifferences { step: h },
        provenance: Provenance::FiniteDifference { step: h },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn nacl() -> Molecule {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    #[test]
    fn higher_elastic_components_preserve_multiplicity_and_request_order() {
        let calculator = GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").unwrap(),
        );
        let molecule = Molecule::from_xyz_str(
            "1\nConjugate-stress polynomial fixture\nH 0 0 0\n",
            crate::CoordinateUnit::Bohr,
        ).unwrap().with_cell(
            crate::periodic::Lattice::new([[4.0,0.0,0.0],[0.0,4.0,0.0],[0.0,0.0,4.0]]).unwrap(),
        );
        let options = GeneratedScfOptions::default();
        let third = [[0,0,0], [0,3,3], [3,0,3], [3,3,0], [0,0,0]];
        let fourth = [[0,0,0,0], [0,0,3,3], [0,3,0,3], [0,3,3,0], [3,0,3,0],
                      [0,3,4,5], [5,4,3,0], [0,0,3,3]];
        let expected_third = [0.4, -0.7, -0.7, -0.7, 0.4];
        let expected_fourth = [1.3, 0.9, 0.9, 0.9, 0.9, -1.1, -1.1, 0.9];
        let mut worst = 0.0_f64;
        for h in [0.02, 0.01] {
            let mut cache = StressCache::new(&calculator, &molecule, &options, h);
            for i in -2..=2 {
                for j in -2..=2 {
                    for k in -2..=2 {
                        for l in -2..=2 {
                            let [x,y,z,t] = [i,j,k,l].map(|v| f64::from(v)*h);
                            // Conjugate stress of the specified cubic and
                            // quartic energy density, differentiated once.
                            let stress = [
                                0.2*x*x -0.35*y*y + (1.3/6.0)*x*x*x +0.45*x*y*y -1.1*y*z*t,
                                0.0, 0.0,
                                -0.7*x*y +0.45*x*x*y -1.1*x*z*t,
                                -1.1*x*y*t,
                                -1.1*x*y*z,
                            ];
                            assert!(cache.values.insert([i,0,0,j,k,l],stress).is_none());
                        }
                    }
                }
            }
            let count = cache.values.len();
            let third_values = third_order_components_from_cache(&mut cache, &third).unwrap();
            let fourth_values = fourth_order_components_from_cache(&mut cache, &fourth).unwrap();
            assert_eq!(cache.values.len(), count);
            assert_eq!(third_values.len(), third.len());
            assert_eq!(fourth_values.len(), fourth.len());
            for (value, expected) in third_values.into_iter().zip(expected_third)
                .chain(fourth_values.into_iter().zip(expected_fourth)) {
                    worst = worst.max((value-expected).abs());
                }
        }
        println!("selected periodic elastic components, maximum absolute error {worst:.3e} Eh/bohr³");
        assert!(worst < 2.0e-10);
    }

    #[test]
    fn rigid_rotation_work_uses_the_current_virial_and_detects_a_real_torque() {
        let deformation = [[1.0, 0.002, 0.0], [0.002, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let stiffness = [1.0, 2.0, 3.0];
        let volume0 = 1.7;
        let volume = volume0 * (1.0 - 0.002_f64.powi(2));
        for lab in [
            [[0.0; 3]; 3],
            [
                [0.12, -0.31, 0.47],
                [0.14, -0.08, -0.26],
                [-0.19, 0.33, 0.09],
            ],
        ] {
            // E(F) = tr(F K F^T)/2 + A:F. A=0 is objective. A fixed
            // laboratory tensor A makes the rigid-rotation work measurable.
            let energy = |f: &[[f64; 3]; 3]| -> f64 {
                (0..3)
                    .flat_map(|i| {
                        (0..3).map(move |j| {
                            0.5 * stiffness[j] * f[i][j].powi(2) + lab[i][j] * f[i][j]
                        })
                    })
                    .sum()
            };
            let gradient: [[f64; 3]; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|j| deformation[i][j] * stiffness[j] + lab[i][j])
            });
            let sigma: [[f64; 3]; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    (0..3)
                        .map(|k| gradient[i][k] * deformation[j][k] / volume)
                        .sum()
                })
            });
            let (voigt, angular) =
                reference_stress_and_angular_work(&sigma, &deformation, volume0).unwrap();
            if lab == [[0.0; 3]; 3] {
                assert!((gradient[0][1] - gradient[1][0] - 0.002).abs() < 1.0e-15);
                assert!(angular.iter().all(|v| v.abs() < 1e-14));
            }
            let steps: [f64; 4] = [0.08, 0.04, 0.02, 0.01];
            for (axis, &(i, j)) in [(1, 2), (2, 0), (0, 1)].iter().enumerate() {
                let rotated = |angle: f64| {
                    let (sin, cos) = angle.sin_cos();
                    let mut f = deformation;
                    for k in 0..3 {
                        f[i][k] = cos * deformation[i][k] - sin * deformation[j][k];
                        f[j][k] = sin * deformation[i][k] + cos * deformation[j][k];
                    }
                    energy(&f)
                };
                let fd = steps.map(|h| (rotated(h) - rotated(-h)) / (2.0 * h));
                if lab == [[0.0; 3]; 3] {
                    assert!((rotated(0.3) - energy(&deformation)).abs() < 2e-15);
                    assert!(fd.iter().all(|v| v.abs() < 1e-13));
                } else {
                    // The closed form for the centered derivative of a rigid
                    // angular displacement is tau * sin(h)/h for this energy.
                    for (&h, value) in steps.iter().zip(fd) {
                        assert!((value - angular[axis] * h.sin() / h).abs() < 1e-13);
                    }
                    let log_error = fd.map(|v| (v - angular[axis]).abs().ln());
                    let x = steps.map(f64::ln);
                    let xm = x.iter().sum::<f64>() / 4.0;
                    let ym = log_error.iter().sum::<f64>() / 4.0;
                    let xx: f64 = x.iter().map(|u| (u - xm).powi(2)).sum();
                    let yy: f64 = log_error.iter().map(|v| (v - ym).powi(2)).sum();
                    let xy: f64 = x
                        .iter()
                        .zip(log_error)
                        .map(|(u, v)| (u - xm) * (v - ym))
                        .sum();
                    let order = xy / xx;
                    let r2 = xy * xy / (xx * yy);
                    let rich = (4.0 * fd[3] - fd[2]) / 3.0;
                    eprintln!(
                        "rotation axis {axis}: torque {:.12} Eh, FD {fd:?}, p={order:.8} R2={r2:.10} C={:.6e} Richardson error {:.3e} Eh",
                        angular[axis],
                        (ym - order * xm).exp(),
                        (rich - angular[axis]).abs()
                    );
                    assert!((order - 2.0).abs() < 0.2 && r2 > 0.999);
                    assert!((rich - angular[axis]).abs() < 3e-10);
                }
            }
            for (axis, &work) in voigt.iter().enumerate() {
                let probe = |h: f64| {
                    let delta = voigt_strain(axis, h).unwrap();
                    let f = std::array::from_fn(|i| {
                        std::array::from_fn(|j| deformation[i][j] + delta[i][j])
                    });
                    energy(&f)
                };
                for h in steps {
                    let fd = (probe(h) - probe(-h)) / (2.0 * h * volume0);
                    assert!((fd - work).abs() < 1e-13);
                }
            }
        }
    }

    /// Cheap always-on Maxwell spot gate (7 stress evaluations): the
    /// transformed probe (module header) makes `C_112 = C_211` an EXACT
    /// energy identity, so the α-swap pair computed from two INDEPENDENT
    /// stencils (pure ε₁ second difference of `T̃₂` vs mixed (ε₁, ε₂)
    /// difference of `T̃₁`) is a real integrability check on the analytic
    /// stress — a missing strain leg breaks it at its own magnitude. The
    /// RAW-σ version of this identity was measured broken at 7.8e-3
    /// Eh/bohr³ on this very fixture (the 1/V(ε) + composition bookkeeping,
    /// not a stress bug): this gate would have caught that misdesign too.
    #[test]
    fn nacl_maxwell_spot_pair_is_symmetric() {
        let calc = calculator();
        let molecule = nacl();
        let scf = GeneratedScfOptions::default();
        let options = ThirdOrderElasticOptions::default();
        let (values, torque) =
            third_order_components(&calc, &molecule, &scf, &options, &[[0, 0, 1], [1, 0, 0]])
                .expect("C112/C211");
        let (c112, c211) = (values[0], values[1]);
        eprintln!(
            "TOEC spot: C112 = {c112:+.5e}, C211 = {c211:+.5e} Eh/bohr³ (Δ = {:.3e}); torque residual = {torque:.3e} Eh",
            (c112 - c211).abs()
        );
        assert!(
            c112.abs() > 1.0e-2,
            "C112 = {c112:.3e} — below the FD floor, vacuous probe"
        );
        assert!(
            torque < 1.0e-6,
            "rotational-invariance residual {torque:.3e} Eh — the analytic stress carries a torque"
        );
        assert!(
            (c112 - c211).abs() < 3.0e-3,
            "Maxwell pair broken: C112 {c112:+.5e} vs C211 {c211:+.5e} Eh/bohr³"
        );
    }

    /// The full TOEC tensor on the NaCl flagship, gated three ways at once:
    ///
    /// 1. MAXWELL / permutation symmetry (measured, never imposed): a strain
    ///    leg missing from the analytic stress makes σ a non-gradient field
    ///    and shows up here directly — the stress-gap bug class.
    /// 2. CUBIC crystal symmetry: rock salt's point group forces
    ///    `C_111 = C_222 = C_333` and `C_112 = C_113 = C_223` (each an exact
    ///    identity between INDEPENDENTLY computed stencils on different
    ///    strain axes).
    /// 3. Non-vacuity: |C_111| well above the FD floor.
    ///
    /// Tolerances are FD-floor calibrated: the second difference carries
    /// ~1e-8/h² ≈ 6e-4 Eh/bohr³ of stress-plateau noise at h = 4e-3, and
    /// |C_111| is O(1e-2..1e-1) — a violated identity lands orders above
    /// the 3e-3 bound, a healthy one well below.
    #[test]
    #[ignore = "runtime: 73 stress SCFs (~35 min); the always-on Maxwell spot gate covers the identity — run explicitly for the full tensor"]
    fn nacl_third_order_constants_satisfy_maxwell_and_cubic_symmetry() {
        let calc = calculator();
        let molecule = nacl();
        let scf = GeneratedScfOptions::default();
        let options = ThirdOrderElasticOptions::default();
        let result = third_order_elastic_constants(&calc, &molecule, &scf, &options).expect("TOEC");
        eprintln!(
            "TOEC NaCl: C111 = {:+.5e}, C112 = {:+.5e}, C123 = {:+.5e}, C144 = {:+.5e}, \
             C456 = {:+.5e} Eh/bohr³; permutation asymmetry = {:.3e}; {} stress evals",
            result.voigt[0][0][0],
            result.voigt[0][0][1],
            result.voigt[0][1][2],
            result.voigt[0][3][3],
            result.voigt[3][4][5],
            result.permutation_asymmetry,
            result.stress_evaluations
        );
        assert!(
            result.voigt[0][0][0].abs() > 1.0e-2,
            "C111 = {:.3e} Eh/bohr³ — below the probe's own noise floor, vacuous",
            result.voigt[0][0][0]
        );
        assert!(
            result.permutation_asymmetry < 3.0e-3,
            "Maxwell/permutation symmetry violated at {:.3e} Eh/bohr³ — a strain leg \
             of the analytic stress is inconsistent",
            result.permutation_asymmetry
        );
        let mut cubic = 0.0f64;
        for (a, b) in [
            (result.voigt[0][0][0], result.voigt[1][1][1]),
            (result.voigt[1][1][1], result.voigt[2][2][2]),
            (result.voigt[0][0][1], result.voigt[0][0][2]),
            (result.voigt[0][0][2], result.voigt[1][1][2]),
        ] {
            // total_cmp, not f64::max: `max` returns the non-NaN operand, so a
            // NaN tensor entry would leave `cubic` at 0.0 and PASS this gate.
            let deviation = (a - b).abs();
            if deviation.total_cmp(&cubic).is_gt() {
                cubic = deviation;
            }
        }
        assert!(
            cubic < 3.0e-3,
            "cubic symmetry of the TOEC tensor broken at {:.3e} Eh/bohr³",
            cubic
        );
    }

    /// Fourth-order spot ASSERTIONS on the full tensor. This builds the whole
    /// `C⁽⁴⁾` (all 244 cached stress evaluations — the same work `--foec`
    /// does; the "spot" is in what is asserted, not in what is computed) and
    /// then checks the pure C_1111 stencil against its cubic partner C_2222
    /// plus the measured α-permutation asymmetry — enough to pin the three
    /// stencil branches. The third difference divides the stress plateau by
    /// h³, so the bound is looser (FD floor ~1e-8/6.4e-8 ≈ 0.16 Eh/bohr³ at
    /// h = 4e-3): this is a STRUCTURE gate, not a precision one, and says so.
    #[test]
    #[ignore = "runtime: the FULL 244-evaluation FOEC tensor (this calls fourth_order_elastic_constants, not a subset); FOEC precision is step-limited — run explicitly"]
    fn nacl_fourth_order_spot_symmetries() {
        let calc = calculator();
        let molecule = nacl();
        let scf = GeneratedScfOptions::default();
        let options = ThirdOrderElasticOptions::default();
        let result =
            fourth_order_elastic_constants(&calc, &molecule, &scf, &options).expect("FOEC");
        eprintln!(
            "FOEC NaCl: C1111 = {:+.5e}, C2222 = {:+.5e}, C1112 = {:+.5e} Eh/bohr³; \
             permutation asymmetry = {:.3e}; {} stress evals",
            result.voigt[0][0][0][0],
            result.voigt[1][1][1][1],
            result.voigt[0][0][0][1],
            result.permutation_asymmetry,
            result.stress_evaluations
        );
        assert!(
            result.voigt[0][0][0][0].is_finite() && result.voigt[0][0][0][0].abs() > 1.0e-2,
            "C1111 = {:.3e} — vacuous probe",
            result.voigt[0][0][0][0]
        );
        let cubic = (result.voigt[0][0][0][0] - result.voigt[1][1][1][1]).abs();
        assert!(
            cubic < 0.5,
            "cubic C1111 vs C2222 broken at {cubic:.3e} Eh/bohr³ (structure gate)"
        );
        // The α-permutation measure the doc promises, asserted rather than
        // merely printed. The third difference divides the ~1e-8 stress
        // plateau by h³ (6.4e-8 at h = 4e-3), so the FD floor alone is ~0.16
        // Eh/bohr³ — this is a STRUCTURE bound (a broken strain leg shows up
        // at the tensor's own O(1) magnitude), not a precision one.
        assert!(
            result.permutation_asymmetry < 2.0,
            "FOEC permutation asymmetry {:.3e} Eh/bohr³ exceeds even the structure \
             bound — an index or stencil error, not FD noise",
            result.permutation_asymmetry
        );
    }
}

// ---------------------------------------------------------------------------
// Reports (design §11c (the surface-wiring backlog)): the thresholds and warnings the CLI used to own.
//
// `--toec` / `--foec` print two judgement calls that a Python or ASE caller of
// the raw `third_order_elastic_constants` never saw: the permutation (Maxwell
// integrability) bound and the rotational (torque) bound. Both are properties
// of the ANALYTIC STRESS, not of the finite-difference step, so crossing them
// means the tensor is wrong rather than noisy — which is exactly the kind of
// thing every surface must be told. The report types below carry the numbers,
// the warning lines and the export table; `cli.rs` prints `messages` verbatim.
// ---------------------------------------------------------------------------

/// A `--toec` run: the third-order constants, the residuals as numbers, the
/// warning lines they triggered, and the full-tensor export table.
#[derive(Clone, Debug)]
pub struct ThirdOrderElasticReport {
    /// The constants themselves (Eh/bohr³, engineering strain).
    pub constants: ThirdOrderElasticConstants,
    /// The strain step the stencil used, `None` on the analytic route (which
    /// differences nothing).
    pub strain_step: Option<f64>,
    /// `# C_abc value` table in GPa, ready to write (`--toec-save`).
    pub table: String,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that crossed a threshold.
    pub warnings: Vec<String>,
}

/// A `--foec` run: the fourth-order constants and the same diagnostics, at the
/// looser permutation bound the third difference forces.
#[derive(Clone, Debug)]
pub struct FourthOrderElasticReport {
    /// The constants themselves (Eh/bohr³, engineering strain).
    pub constants: FourthOrderElasticConstants,
    /// The strain step the stencil used (always `Some` today: the analytic
    /// fourth order is a typed refusal).
    pub strain_step: Option<f64>,
    /// `# C_abcd value` table in GPa, ready to write (`--foec-save`).
    pub table: String,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that crossed a threshold.
    pub warnings: Vec<String>,
}

/// Third-order elastic constants WITH the integrability/torque judgement.
///
/// Prefer this over [`third_order_elastic_constants`] in application code: the
/// bare constants carry the residuals as fields but say nothing about the
/// thresholds, and a `permutation_asymmetry` above 3e-3 Eh/bohr³ means the
/// analytic stress is not integrable — a wrong tensor, not a coarse step.
pub fn third_order_elastic_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
) -> Result<ThirdOrderElasticReport> {
    use crate::elastic::EH_PER_BOHR3_TO_GPA;
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "toec: [experimental] C3_abc = (1/V0) d3E/de_a de_b de_c, ENGINEERING \
         strain (not Brugger constants; conversion mixes in C2 terms), \
         clamped-ion; route = {}",
        options.route.label()
    ));
    log.say(match options.route {
        // The cost is said BEFORE the run, not after it: one order-3
        // six-variable frozen pass per ordered triple was MEASURED at 903.7 s
        // of single-thread CPU on a two-atom NaCl Gamma cell, so a full tensor
        // is ~54 CPU-hours there and grows with the cell (design section 12
        // The heavy-gate backlog). A caller who only wants a few components has
        // `analytic_third_order_components`.
        HighOrderElasticRoute::Analytic => "toec: 6 strain CPHF legs and 216 ordered 2n+1 \
             assemblies (one per ordered triple: nothing is scattered, so the permutation \
             measure below compares independent assemblies). COST: one order-3 six-variable \
             frozen-functional pass per triple, MEASURED 903.7 s single-thread CPU on a \
             two-atom NaCl Gamma cell (143.2 s fixed for the SCF + six strain legs) => ~2.0e5 \
             s CPU for the full tensor; design section 12 the heavy-gate backlog"
            .to_string(),
        HighOrderElasticRoute::StressDifferences { .. } => "toec: 73 stress SCFs through the \
             symmetric probe T = (1/V0) dE/de built from the analytic stress"
            .to_string(),
    });
    let result = match options.route {
        HighOrderElasticRoute::Analytic => {
            analytic_third_order_elastic_constants(calculator, molecule, scf_options, options)?
        }
        HighOrderElasticRoute::StressDifferences { .. } => {
            third_order_elastic_constants(calculator, molecule, scf_options, options)?
        }
    };
    log.say(format!(
        "toec: permutation (Maxwell) asymmetry = {:.3e} Eh/bohr^3, rotational \
         (torque) residual = {}, over {} stress evaluation(s) / {} 2n+1 assembly(ies)",
        result.permutation_asymmetry,
        match result.rotational_residual {
            Some(value) => format!("{value:.3e} Eh"),
            None => "NOT MEASURED (the analytic route builds no G = V*sigma*(1+e)^-1)".to_string(),
        },
        result.stress_evaluations,
        result.frozen_evaluations
    ));
    log.say(format!("toec: provenance = {:?}", result.provenance));
    // Negated forms: a NaN must warn, not slip through as "small".
    if !(result.permutation_asymmetry <= 3.0e-3) {
        log.warn(
            "toec: WARNING permutation asymmetry exceeds the calibrated 3e-3 \
             Eh/bohr^3 — an integrability (Maxwell) violation, not FD noise",
        );
    }
    if let Some(residual) = result.rotational_residual {
        if !(residual <= 1.0e-6) {
            log.warn(
                "toec: WARNING rotational-invariance residual exceeds 1e-6 Eh — the \
                 analytic stress carries a torque",
            );
        }
    }
    for line in &result.warnings {
        log.warn(format!("toec: {line}"));
    }
    let mut table = String::new();
    table.push_str("# gxtb-rs TOEC: C3_abc (Voigt 1-based, GPa; engineering strain)\n");
    table.push_str(&format!(
        "# route {}; permutation asymmetry {:.6e} Eh/bohr^3; step {}\n",
        result.route.as_str(),
        result.permutation_asymmetry,
        match result.route.step() {
            Some(step) => format!("{step:.3e}"),
            None => "none (analytic)".to_string(),
        }
    ));
    for alpha in 0..6 {
        for beta in alpha..6 {
            for gamma in beta..6 {
                let value = result.voigt[alpha][beta][gamma] * EH_PER_BOHR3_TO_GPA;
                table.push_str(&format!(
                    "C{}{}{} {value:.6}\n",
                    alpha + 1,
                    beta + 1,
                    gamma + 1
                ));
            }
        }
    }
    for (label, value) in [
        ("C111", result.voigt[0][0][0]),
        ("C112", result.voigt[0][0][1]),
        ("C123", result.voigt[0][1][2]),
        ("C144", result.voigt[0][3][3]),
        ("C155", result.voigt[0][4][4]),
        ("C456", result.voigt[3][4][5]),
    ] {
        log.say(format!(
            "toec: {label} = {:+10.3} GPa",
            value * EH_PER_BOHR3_TO_GPA
        ));
    }
    let (messages, warnings) = log.into_parts();
    let strain_step = result.route.step();
    Ok(ThirdOrderElasticReport {
        constants: result,
        strain_step,
        table,
        messages,
        warnings,
    })
}

/// Fourth-order elastic constants WITH the same judgement.
///
/// The permutation bound here is 2.0 Eh/bohr³, not 3e-3: the third difference
/// amplifies the stress noise floor by `1/h³` (~0.16 Eh/bohr³ of pure FD floor
/// at `h = 4e-3`), so the threshold is a STRUCTURE bound — crossing it means an
/// index or stencil error, and staying under it does not make these
/// spectroscopy-grade numbers.
pub fn fourth_order_elastic_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &ThirdOrderElasticOptions,
) -> Result<FourthOrderElasticReport> {
    use crate::elastic::EH_PER_BOHR3_TO_GPA;
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    let result = match options.route {
        HighOrderElasticRoute::Analytic => {
            log.say(
                "foec: [experimental] C4_abcd = (1/V0) d4E/de_a de_b de_c de_d, \
                 ENGINEERING strain, clamped-ion; route = analytic 2n+2 strain response",
            );
            analytic_fourth_order_elastic_constants(calculator, molecule, scf_options, options)?
        }
        HighOrderElasticRoute::StressDifferences { .. } => {
            log.say(format!(
                "foec: [experimental] C4_abcd = (1/V0) d4E/de_a de_b de_c de_d, \
                 ENGINEERING strain, clamped-ion; route = {} — 244 stress SCFs, and the \
                 third difference amplifies the stress noise floor by 1/h^3: treat the \
                 values as structure-level, not spectroscopy",
                options.route.label()
            ));
            fourth_order_elastic_constants(calculator, molecule, scf_options, options)?
        }
    };
    log.say(format!(
        "foec: permutation asymmetry = {:.3e} Eh/bohr^3, rotational (torque) \
         residual = {}, over {} stress evaluations",
        result.permutation_asymmetry,
        match result.rotational_residual {
            Some(value) => format!("{value:.3e} Eh"),
            None => "NOT MEASURED".to_string(),
        },
        result.stress_evaluations
    ));
    log.say(format!("foec: provenance = {:?}", result.provenance));
    if let Some(residual) = result.rotational_residual {
        if !(residual <= 1.0e-6) {
            log.warn(
                "foec: WARNING rotational-invariance residual exceeds 1e-6 Eh — the \
                 analytic stress carries a torque",
            );
        }
    }
    // The permutation measure gets the same treatment as --toec's, at the
    // looser STRUCTURE bound the third difference forces (1/h^3 on the
    // stress plateau is ~0.16 Eh/bohr^3 of pure FD floor at h = 4e-3).
    if !(result.permutation_asymmetry <= 2.0) {
        log.warn(
            "foec: WARNING permutation asymmetry exceeds the 2.0 Eh/bohr^3 \
             structure bound — an index or stencil error, not FD noise",
        );
    }
    for (label, value) in [
        ("C1111", result.voigt[0][0][0][0]),
        ("C1112", result.voigt[0][0][0][1]),
        ("C1122", result.voigt[0][0][1][1]),
        ("C1123", result.voigt[0][0][1][2]),
        ("C4444", result.voigt[3][3][3][3]),
    ] {
        log.say(format!(
            "foec: {label} = {:+10.3} GPa",
            value * EH_PER_BOHR3_TO_GPA
        ));
    }
    let mut table = String::new();
    table.push_str("# gxtb-rs FOEC: C4_abcd (Voigt 1-based, GPa; engineering strain)\n");
    table.push_str(&format!(
        "# route {}; permutation asymmetry {:.6e} Eh/bohr^3; step {}\n",
        result.route.as_str(),
        result.permutation_asymmetry,
        match result.route.step() {
            Some(step) => format!("{step:.3e}"),
            None => "none (analytic)".to_string(),
        }
    ));
    for alpha in 0..6 {
        for beta in alpha..6 {
            for gamma in beta..6 {
                for delta in gamma..6 {
                    let value = result.voigt[alpha][beta][gamma][delta] * EH_PER_BOHR3_TO_GPA;
                    table.push_str(&format!(
                        "C{}{}{}{} {value:.6}\n",
                        alpha + 1,
                        beta + 1,
                        gamma + 1,
                        delta + 1
                    ));
                }
            }
        }
    }
    let (messages, warnings) = log.into_parts();
    let strain_step = result.route.step();
    Ok(FourthOrderElasticReport {
        constants: result,
        strain_step,
        table,
        messages,
        warnings,
    })
}
