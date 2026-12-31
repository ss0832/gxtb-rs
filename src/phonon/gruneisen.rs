// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Mode Grüneisen parameters `γ_qν = −(V/ω_ν)·dω_ν/dV` by central finite
//! difference of `D(q)` under isotropic volume strain, with eigenvector-overlap
//! mode tracking, plus quasi-harmonic (QHA) thermal expansion `α(T)`
//! (finite-difference Grüneisen parameters).
//!
//! # Strain convention (load-bearing)
//!
//! The volume derivative is realized as a UNIFORM DILATION: the lattice
//! vectors AND the cartesian atom positions are both scaled by `(1 ± e)`,
//! where `e` is the dimensionless linear strain
//! ([`GruneisenOptions::volume_strain_step`]). The cell volume then scales as
//! `V(±e) = V₀(1 ± e)³`, i.e. `dV/V = 3e + O(e²)` — the finite difference
//! below divides by the EXACT `V(+e) − V(−e)`, so no small-`e` expansion of
//! the volume enters. Fractional atom coordinates are strain-invariant under
//! this map; internal (Wyckoff-free) coordinates are NOT re-relaxed at the
//! strained volumes — the γ computed here is the fixed-fractional-coordinate
//! Grüneisen parameter. For crystals whose atoms sit on symmetry-fixed
//! positions the two definitions coincide; for others the internal-relaxation
//! contribution is a recorded deferral, not a silent approximation.
//!
//! # Mode tracking
//!
//! On degenerate or crossing branches `dω/dV` per SORT INDEX is undefined —
//! sorting the three spectra (−e, 0, +e) by frequency and differencing
//! position-by-position silently scrambles the derivative whenever two
//! branches cross inside the strain window. The spectra are therefore matched
//! by EIGENVECTOR OVERLAP: reference modes are grouped into degenerate
//! clusters, each strained mode is assigned to the reference cluster
//! maximizing `|⟨u|v⟩|` (for a cluster, the projection norm onto its
//! subspace, which reduces to `|u†v|` for a non-degenerate mode), and the
//! assignment is REFUSED with an error naming the q point and the mode when
//! the best capacity-respecting overlap is ≤ [`OVERLAP_MINIMUM`]. Within a
//! degenerate cluster the members share the cluster-mean γ: isotropic strain
//! preserves the point group, so symmetry-protected multiplets shift
//! together, and an accidental degeneracy that splits under strain is not
//! resolvable mode-by-mode from frequencies alone.
//!
//! # Units
//!
//! - γ is dimensionless; `e` is dimensionless linear strain.
//! - Frequencies are quoted in cm⁻¹ (imaginary modes negative, the
//!   [`frequencies_cm`](crate::phonon::dynmat::frequencies_cm) convention);
//!   the γ ratio is unit-free.
//! - Volumes in bohr³, bulk modulus in Eh/bohr³ (atomic units; divide GPa by
//!   `29_421.026_486` — see the constant in [`crate::elastic`]).
//! - `α(T)` is the LINEAR thermal-expansion coefficient in 1/K
//!   (`α_volumetric = 3α`); the per-mode heat capacity is in Eh/K.
//!
//! # Coupling to the elastic module (deliberately loose)
//!
//! [`thermal_expansion`] takes the bulk modulus as a PLAIN NUMBER instead of
//! calling into [`crate::elastic`]: the caller may source B from the elastic
//! tensor (Voigt/Reuss/Hill), from experiment, or from a different level of
//! theory, and this module must not hard-wire that choice (nor grow a
//! dependency edge phonon → elastic that nothing else needs).

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::phonon::dynmat::{
    DynamicalMatrix, ForceConstants, apply_acoustic_sum_rule, dynamical_matrix,
    force_constants_from_supercell,
};

/// Default linear strain step `e` (dimensionless). Calibration: the FD error
/// of γ is O(e²) relative (measured 2e-6 absolute on the closed-form chain
/// gate at e = 2e-3), while the SCF-noise floor of the strained frequencies
/// grows as 1/e — 2e-3 sits comfortably between both walls for the tightened
/// phonon SCF tolerances (`dynmat::tightened_scf`).
pub const DEFAULT_VOLUME_STRAIN_STEP: f64 = 2.0e-3;

/// Modes with reference `|ω| <` this (cm⁻¹) are SKIPPED, not differentiated.
///
/// This is a DIVERGENCE GUARD on `γ = −(V/ω)dω/dV`, not a mode
/// classification: `γ` blows up as `ω → 0` for ANY mode, at Γ and at every
/// other `q`, so a soft optical branch is skipped for exactly the same reason
/// an acoustic one is, and the cut never asserts that a mode is a
/// translation. (Which modes are rigid-body is a rank-and-projection
/// question, settled in [`crate::hessian::rigid_body`] and, for the periodic
/// force constants, by [`super::dynmat::apply_acoustic_sum_rule`] — never by
/// a frequency comparison.) Post-ASR the Γ acoustic modes sit below ~1 cm⁻¹
/// on the analytic route (see `tests/phonon.rs`) and fall inside this guard
/// as a consequence, not as its purpose.
///
/// Calibration/impact: the softest genuine optical branches in the phonon
/// fixtures sit above ~40 cm⁻¹, an order of magnitude clear of this cut, so
/// no physical mode is silently dropped; a skipped mode records a
/// [`SkipReason`] instead of emitting NaN, so the skip is visible rather than
/// silent.
pub const ACOUSTIC_SKIP_CM: f64 = 5.0;

/// Minimum accepted tracking overlap `|⟨u|v⟩|` (dimensionless, ∈ [0, 1]).
/// Below this the assignment is ambiguous and the computation REFUSES.
/// Calibration: clean tracking on the fixtures measures > 0.999; a strained
/// eigenvector mixed equally over two reference modes gives 1/√2 ≈ 0.71 and
/// over three gives 1/√3 ≈ 0.58 — 0.6 rejects three-way scrambles outright
/// and leaves two-way mixing to the degenerate-cluster machinery (which
/// resolves it by construction whenever the pair is clustered).
pub const OVERLAP_MINIMUM: f64 = 0.6;

/// Two adjacent reference modes closer than this (cm⁻¹) are treated as one
/// degenerate cluster. Calibration: symmetry-degenerate eigenvalues from the
/// real-embedding solver agree to ~1e-3 cm⁻¹ on stiff modes (relative ~1e-6),
/// well inside 0.05, while the smallest genuine splittings in the fixtures
/// are ≳ 20 cm⁻¹; impact of a false merge is only that the pair shares its
/// mean γ, never a wrong assignment. Modes with `|ω| <` [`ACOUSTIC_SKIP_CM`]
/// are additionally merged into a single near-zero cluster, because ω = √λ
/// has infinite slope at λ = 0 and eigenvalue noise there scatters ω by more
/// than any fixed spacing tolerance.
pub const DEGENERACY_TOLERANCE_CM: f64 = 0.05;

/// Hermiticity tolerance for `D(q)` (Eh/bohr² scale) — mirrors
/// `dynmat::frequencies_cm`, which asserts rather than imposes Hermiticity.
const HERMITICITY_TOLERANCE: f64 = 1.0e-8;

/// Boltzmann constant in Eh/K: `k_B = 3.166808578545117e-06` Eh/K, the same
/// value the SCF electronic-temperature machinery uses
/// ([`crate::scf::KT_PER_KELVIN`]) — one thermodynamic constant per crate.
const BOLTZMANN_EH_PER_K: f64 = crate::scf::KT_PER_KELVIN;


/// Options for the SCF-backed [`mode_gruneisen`] driver.
#[derive(Clone, Debug, PartialEq)]
pub struct GruneisenOptions {
    /// Linear strain step `e` (dimensionless); the two strained force-constant
    /// sets are built at `(1 − e)` and `(1 + e)` uniform dilation.
    pub volume_strain_step: f64,
    /// BvK supercell replication for the three force-constant builds; q points
    /// must be commensurate with it.
    pub replication: [usize; 3],
    /// Apply the acoustic sum rule to each force-constant set (default true).
    pub asr: bool,
}

impl GruneisenOptions {
    /// Defaults ([`DEFAULT_VOLUME_STRAIN_STEP`], ASR on) with an explicit
    /// replication.
    pub fn new(replication: [usize; 3]) -> Self {
        Self {
            volume_strain_step: DEFAULT_VOLUME_STRAIN_STEP,
            replication,
            asr: true,
        }
    }
}

impl Default for GruneisenOptions {
    /// `[1, 1, 1]` replication (Γ-only); crystals want a real grid.
    fn default() -> Self {
        Self::new([1, 1, 1])
    }
}

/// Why a mode's γ was not computed (recorded instead of emitting NaN).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    /// `|ω| <` [`ACOUSTIC_SKIP_CM`]: `γ = −(V/ω)dω/dV` is undefined as
    /// ω → 0. A DIVERGENCE guard on the formula, not a claim that the mode is
    /// a translation.
    AcousticNearZero,
    /// The reference mode is imaginary (ω reported negative): the harmonic
    /// frequency is not real, so its logarithmic volume derivative has no
    /// meaning at this geometry.
    Imaginary,
    /// At least one tracked member has zero or imaginary frequency under strain.
    UnstableUnderStrain { minus: bool, plus: bool },
}

impl std::fmt::Display for SkipReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AcousticNearZero => write!(
                f,
                "|ω| < {ACOUSTIC_SKIP_CM} cm⁻¹ (acoustic/near-zero): γ = −(V/ω)dω/dV undefined"
            ),
            Self::Imaginary => write!(f, "imaginary mode: γ undefined off the harmonic minimum"),
            Self::UnstableUnderStrain { minus, plus } => {
                let side = match (minus, plus) {
                    (true, true) => "both strains",
                    (true, false) => "negative strain",
                    (false, _) => "positive strain",
                };
                write!(
                    f,
                    "a tracked mode is unstable at {side}; its cluster has no logarithmic frequency derivative"
                )
            }
        }
    }
}

/// One phonon mode at one q point.
#[derive(Clone, Debug, PartialEq)]
pub struct GruneisenMode {
    /// Unstrained harmonic frequency (cm⁻¹, imaginary negative).
    pub frequency_cm: f64,
    /// `γ = −(V/ω)dω/dV` (dimensionless); `None` when skipped.
    pub gruneisen: Option<f64>,
    /// Present exactly when `gruneisen` is `None`.
    pub skip_reason: Option<SkipReason>,
    /// Worst tracking overlap of the −e spectrum onto this mode's reference
    /// cluster (dimensionless ∈ [0, 1]; gated > [`OVERLAP_MINIMUM`]).
    pub overlap_minus: f64,
    /// Same for the +e spectrum.
    pub overlap_plus: f64,
    /// Size of the degenerate cluster this mode was tracked in (1 = plain
    /// `|u†v|` matching; > 1 = subspace tracking, cluster-mean γ).
    pub cluster_size: usize,
}

/// All modes of one q point.
#[derive(Clone, Debug, PartialEq)]
pub struct GruneisenQPoint {
    /// Fractional q (units of the primitive reciprocal vectors).
    pub q: [f64; 3],
    /// Modes in ascending reference-frequency order.
    pub modes: Vec<GruneisenMode>,
}

/// Mode Grüneisen parameters over a q list.
#[derive(Clone, Debug, PartialEq)]
pub struct GruneisenResult {
    /// Force-constant diagnostics, labelled by their strain.
    pub warnings: Vec<String>,
    /// One entry per requested q, in input order.
    pub q_points: Vec<GruneisenQPoint>,
    /// Unstrained primitive-cell volume V₀ (bohr³).
    pub volume: f64,
    /// The linear strain step `e` the finite difference used (dimensionless).
    pub volume_strain_step: f64,
}

/// SCF-backed driver: three analytic BvK supercell Hessians (at `1 − e`, `1`,
/// `1 + e` uniform dilation) → force constants → tracked central FD of every
/// commensurate q in `q_list`. See the module docs for the strain and
/// tracking conventions; γ per mode is `−(V₀/ω_ν)·(ω_ν(+e) − ω_ν(−e)) /
/// (V(+e) − V(−e))`.
pub fn mode_gruneisen(
    calculator: &crate::calculator::GxtbCalculator,
    primitive: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &GruneisenOptions,
    q_list: &[[f64; 3]],
) -> Result<GruneisenResult> {
    let lattice = primitive.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "Grüneisen parameters need a periodic cell on the primitive molecule".to_string(),
        )
    })?;
    if !lattice.is_bulk() {
        return Err(GxtbError::InvalidInput(
            "volume Grüneisen parameters require three periodic axes".into(),
        ));
    }
    let step = options.volume_strain_step;
    validate_strain_step(step)?;
    if q_list.is_empty() {
        return Err(GxtbError::InvalidInput(
            "Grüneisen q list is empty: nothing to differentiate".to_string(),
        ));
    }
    // Commensurability pre-check BEFORE the three supercell Hessians: the same
    // rule dynamical_matrix enforces, hoisted so a bad q fails in microseconds
    // instead of after minutes of SCF.
    for q in q_list {
        for (axis, (&component, &count)) in q.iter().zip(options.replication.iter()).enumerate() {
            let scaled = component * count as f64;
            if !((scaled - scaled.round()).abs() <= 1.0e-9) {
                return Err(GxtbError::InvalidInput(format!(
                    "Grüneisen q = {q:?} is not commensurate with the {:?} supercell along \
                     axis {axis} (q_i*N_i = {scaled:.6})",
                    options.replication
                )));
            }
        }
    }
    let volume = lattice.volume();

    let mut sets = Vec::with_capacity(3);
    for scale in [1.0 - step, 1.0, 1.0 + step] {
        let strained = uniformly_dilated(primitive, scale)?;
        let (mut fc, _supercell) = force_constants_from_supercell(
            calculator,
            &strained,
            options.replication,
            scf_options,
        )?;
        if options.asr {
            apply_acoustic_sum_rule(&mut fc);
        }
        sets.push(fc);
    }
    // Masses and atom count are strain-independent, so the UNstrained
    // primitive parametrizes all three dynamical matrices.
    mode_gruneisen_from_force_constants(
        &sets[0], &sets[1], &sets[2], primitive, volume, step, q_list,
    )
}

/// The finite-difference core, taking the three force-constant sets directly
/// (`fc_minus` at `1 − e`, `fc_reference` unstrained, `fc_plus` at `1 + e`).
/// Public so closed-form force constants (tests, model Hamiltonians) can
/// exercise the γ machinery without any SCF. `volume` is the UNstrained
/// primitive-cell volume in bohr³; `volume_strain_step` is the linear strain
/// `e`; `primitive` supplies masses and the atom count only.
pub fn mode_gruneisen_from_force_constants(
    fc_minus: &ForceConstants,
    fc_reference: &ForceConstants,
    fc_plus: &ForceConstants,
    primitive: &Molecule,
    volume: f64,
    volume_strain_step: f64,
    q_list: &[[f64; 3]],
) -> Result<GruneisenResult> {
    let mut warnings = Vec::new();
    let mut failed = Vec::new();
    for (label, fc) in [
        ("negative strain", fc_minus),
        ("zero strain", fc_reference),
        ("positive strain", fc_plus),
    ] {
        if !fc.converged {
            failed.push(label);
        }
        warnings.extend(
            fc.warnings
                .iter()
                .map(|line| format!("Grüneisen {label}: {line}")),
        );
    }
    if !failed.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "Grüneisen force constants unconverged at {}; {}",
            failed.join(", "),
            warnings.join(" | ")
        )));
    }
    let step = volume_strain_step;
    validate_strain_step(step)?;
    if !(volume > 0.0 && volume.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "Grüneisen reference volume must be a positive finite number of bohr³, got {volume}"
        )));
    }
    if q_list.is_empty() {
        return Err(GxtbError::InvalidInput(
            "Grüneisen q list is empty: nothing to differentiate".to_string(),
        ));
    }
    for (label, fc) in [("−e", fc_minus), ("+e", fc_plus)] {
        if fc.replication != fc_reference.replication
            || fc.primitive_atoms != fc_reference.primitive_atoms
        {
            return Err(GxtbError::DimensionMismatch {
                context: format!("Grüneisen {label} force-constant set"),
                expected: format!(
                    "replication {:?}, {} atoms",
                    fc_reference.replication, fc_reference.primitive_atoms
                ),
                actual: format!(
                    "replication {:?}, {} atoms",
                    fc.replication, fc.primitive_atoms
                ),
            });
        }
    }

    let relative_volume_span = 2.0 * step * (3.0 + step * step);

    let mut q_points = Vec::with_capacity(q_list.len());
    for &q in q_list {
        let reference = complex_eigenmodes(&dynamical_matrix(fc_reference, primitive, q)?)?;
        let minus = complex_eigenmodes(&dynamical_matrix(fc_minus, primitive, q)?)?;
        let plus = complex_eigenmodes(&dynamical_matrix(fc_plus, primitive, q)?)?;

        let clusters = cluster_modes(&reference.frequencies_cm);
        let tracked_minus = assign_modes(&reference, &clusters, &minus, q, "−e")?;
        let tracked_plus = assign_modes(&reference, &clusters, &plus, q, "+e")?;

        // Per-cluster means of the tracked strained frequencies (cm⁻¹) and
        // the worst tracking overlap on each side.
        let mut cluster_stats = Vec::with_capacity(clusters.len());
        for (index, cluster) in clusters.iter().enumerate() {
            let stats_minus = cluster_side_stats(&tracked_minus, &minus, index, cluster.len())?;
            let stats_plus = cluster_side_stats(&tracked_plus, &plus, index, cluster.len())?;
            let reference_mean = cluster
                .iter()
                .map(|&m| reference.frequencies_cm[m])
                .sum::<f64>()
                / cluster.len() as f64;
            cluster_stats.push((reference_mean, stats_minus, stats_plus));
        }

        let mut modes = Vec::with_capacity(reference.frequencies_cm.len());
        for (cluster_index, cluster) in clusters.iter().enumerate() {
            let (omega0, minus, plus) = cluster_stats[cluster_index];
            for &member in cluster {
                let frequency_cm = reference.frequencies_cm[member];
                let (gruneisen, skip_reason) = if omega0 < ACOUSTIC_SKIP_CM {
                    let reason = if frequency_cm <= -ACOUSTIC_SKIP_CM {
                        SkipReason::Imaginary
                    } else {
                        SkipReason::AcousticNearZero
                    };
                    (None, Some(reason))
                } else if !minus.stable || !plus.stable {
                    (
                        None,
                        Some(SkipReason::UnstableUnderStrain {
                            minus: !minus.stable,
                            plus: !plus.stable,
                        }),
                    )
                } else {
                    let gamma = -(plus.mean - minus.mean) / (omega0 * relative_volume_span);
                    if !gamma.is_finite() {
                        let (mean_minus, mean_plus) = (minus.mean, plus.mean);
                        return Err(GxtbError::InvalidInput(format!(
                            "Grüneisen γ is not finite at q = {q:?} for the mode at \
                             {omega0:.3} cm⁻¹ (FD {mean_minus:.6} → {mean_plus:.6} cm⁻¹): \
                             the strained spectra are inconsistent"
                        )));
                    }
                    (Some(gamma), None)
                };
                modes.push(GruneisenMode {
                    frequency_cm,
                    gruneisen,
                    skip_reason,
                    overlap_minus: minus.worst_overlap,
                    overlap_plus: plus.worst_overlap,
                    cluster_size: cluster.len(),
                });
            }
        }
        // Clusters were built over the ascending frequency order, so `modes`
        // is ascending as well.
        q_points.push(GruneisenQPoint { q, modes });
    }

    Ok(GruneisenResult {
        warnings,
        q_points,
        volume,
        volume_strain_step: step,
    })
}

/// Einstein (single-oscillator) heat capacity of one mode, in Eh/K:
/// `c_v(ω, T) = k_B x² eˣ/(eˣ − 1)²` with `x = ħω/(k_B T)`, `ħω` taken from
/// the cm⁻¹ frequency via `Eh = ω_cm / 219474.63…`. Limits: `c_v → k_B`
/// (classical) as T → ∞ and `c_v → 0` as T → 0; `T = 0` returns exactly 0.
///
/// # Panics
///
/// On non-finite or non-positive `frequency_cm`, and on non-finite or
/// negative `temperature` — both are caller programming errors, not data.
pub fn einstein_heat_capacity(frequency_cm: f64, temperature: f64) -> f64 {
    assert!(
        frequency_cm.is_finite() && frequency_cm > 0.0,
        "Einstein c_v needs a positive finite frequency in cm⁻¹, got {frequency_cm}"
    );
    assert!(
        temperature.is_finite() && temperature >= 0.0,
        "Einstein c_v needs a finite temperature ≥ 0 K, got {temperature}"
    );
    if temperature == 0.0 {
        return 0.0;
    }
    let x = super::thermo::reduced_frequency(frequency_cm, temperature);
    if x.is_infinite() {
        return 0.0;
    }
    // Series switch at x < 1e-6: c_v/k_B = 1 − x²/12 + O(x⁴); the truncation
    // error (x⁴/240 ≈ 4e-27) is far below double precision, while the direct
    // expression underflows (eˣ − 1)² to zero for extreme T and would divide
    // 0/0.
    if x < 1.0e-6 {
        return BOLTZMANN_EH_PER_K * (1.0 - x * x / 12.0);
    }
    // x² e^{−x} computed as (x·e^{−x/2})² so a huge x underflows cleanly to 0
    // instead of producing inf·0; 1 − e^{−x} via expm1 keeps small x exact.
    let damped = x * (-0.5 * x).exp();
    let denominator = (-x).exp_m1(); // e^{−x} − 1 ∈ [−1, 0)
    BOLTZMANN_EH_PER_K * (damped * damped) / (denominator * denominator)
}

/// QHA LINEAR thermal expansion `α(T)` in 1/K:
///
/// ```text
///   α(T) = 1/(3 B V) · (1/N_q) Σ_q Σ_ν c_v(ω_qν, T) · γ_qν
/// ```
///
/// with `c_v` the per-mode Einstein heat capacity (Eh/K,
/// [`einstein_heat_capacity`]; `k_B = 3.166808578545117e-06` Eh/K), `B` the
/// bulk modulus in Eh/bohr³ and `V` the primitive-cell volume in bohr³ —
/// [`GruneisenResult::volume`] is the natural argument. The volumetric
/// coefficient is `3α`. Every q in the result carries equal weight `1/N_q`,
/// which is exact when the q list is (a subset closed under the star of) the
/// uniform commensurate grid. SKIPPED modes (acoustic at Γ, imaginary)
/// contribute ZERO — on a converging grid the acoustic-Γ measure vanishes,
/// but on a coarse grid this is an approximation the caller should know
/// about, hence this sentence.
///
/// `B` is a plain input by design: see the module docs on the deliberately
/// loose coupling to [`crate::elastic`].
///
/// # Panics
///
/// On non-finite or non-positive `bulk_modulus` or `volume`, and on any
/// non-finite or negative temperature — programming errors, not data. (The
/// signature returns a plain `Vec` per the plan; failing loudly here beats
/// returning NaN.)
pub fn thermal_expansion(
    gruneisen: &GruneisenResult,
    bulk_modulus: f64,
    volume: f64,
    temperatures: &[f64],
) -> Vec<f64> {
    assert!(
        bulk_modulus.is_finite() && bulk_modulus > 0.0,
        "thermal expansion needs a positive finite bulk modulus in Eh/bohr³, got {bulk_modulus}"
    );
    assert!(
        volume.is_finite() && volume > 0.0,
        "thermal expansion needs a positive finite cell volume in bohr³, got {volume}"
    );
    assert!(
        !gruneisen.q_points.is_empty(),
        "thermal expansion needs at least one q point in the Grüneisen result"
    );
    let weight = 1.0 / gruneisen.q_points.len() as f64;
    temperatures
        .iter()
        .map(|&temperature| {
            assert!(
                temperature.is_finite() && temperature >= 0.0,
                "thermal expansion needs finite temperatures ≥ 0 K, got {temperature}"
            );
            if temperature == 0.0 {
                return 0.0;
            }
            let mut sum = 0.0;
            for q_point in &gruneisen.q_points {
                for mode in &q_point.modes {
                    if let Some(gamma) = mode.gruneisen {
                        sum += einstein_heat_capacity(mode.frequency_cm, temperature) * gamma;
                    }
                }
            }
            sum * weight / (3.0 * bulk_modulus * volume)
        })
        .collect()
}

/// NaN-safe strain-step validation (the `!(…)` form rejects NaN too).
fn validate_strain_step(step: f64) -> Result<()> {
    if !(step > 0.0 && step < 0.1) {
        return Err(GxtbError::InvalidInput(format!(
            "Grüneisen volume strain step must be a dimensionless linear strain in (0, 0.1), \
             got {step}; the FD error grows as e² above and the frequency-noise \
             amplification as 1/e below"
        )));
    }
    Ok(())
}

/// Uniform dilation: lattice vectors AND cartesian positions scaled by
/// `scale` (fractional coordinates invariant).
fn uniformly_dilated(primitive: &Molecule, scale: f64) -> Result<Molecule> {
    let diagonal = scale - 1.;
    crate::elastic::strained_molecule(
        primitive,
        &[[diagonal, 0., 0.], [0., diagonal, 0.], [0., 0., diagonal]],
    )
}

/// Eigenpairs of one complex Hermitian `D(q)`, via the same real embedding
/// `[[Re, −Im], [Im, Re]]` as
/// [`frequencies_cm`](crate::phonon::dynmat::frequencies_cm), but KEEPING the
/// eigenvectors. The embedded eigenvector `(x; y)` of the doubled problem
/// encodes the complex eigenvector `x + iy`; each complex mode owns a
/// two-dimensional real eigenspace (spanned by `(x; y)` and `(−y; x)`, the
/// image of multiplication by i), and BOTH orthonormal members are stored so
/// overlaps can be evaluated as real projections — for complex unit vectors
/// u, v the projection of the realified v onto the realified span of u equals
/// `|u†v|` exactly, which sidesteps every phase and within-pair basis
/// ambiguity.
struct EigenModes {
    /// Ascending; cm⁻¹, imaginary negative.
    frequencies_cm: Vec<f64>,
    /// Per mode, the two orthonormal embedded eigenvectors (each `2n` long).
    vectors: Vec<[Vec<f64>; 2]>,
}

fn complex_eigenmodes(dynamical: &DynamicalMatrix) -> Result<EigenModes> {
    let n = dynamical.real.nrows();
    // Hermiticity asserted, never imposed (same tolerance and reasoning as
    // dynmat). NaN entries cannot surface in the accumulation (f64::max
    // ignores NaN) — they are refused at the eigenvalue finiteness check
    // below instead.
    let mut asymmetry = 0.0f64;
    for row in 0..n {
        for column in 0..n {
            asymmetry = asymmetry
                .max((dynamical.real[(row, column)] - dynamical.real[(column, row)]).abs());
            asymmetry = asymmetry
                .max((dynamical.imag[(row, column)] + dynamical.imag[(column, row)]).abs());
        }
    }
    if !(asymmetry <= HERMITICITY_TOLERANCE) {
        return Err(GxtbError::InvalidInput(format!(
            "D(q) is not Hermitian to {HERMITICITY_TOLERANCE:.1e} (worst deviation \
             {asymmetry:.3e}) — cannot extract Grüneisen eigenpairs from inconsistent \
             force constants"
        )));
    }

    let mut embedded = Matrix::zeros(2 * n, 2 * n);
    for row in 0..n {
        for column in 0..n {
            let re = dynamical.real[(row, column)];
            let im = dynamical.imag[(row, column)];
            embedded[(row, column)] = re;
            embedded[(n + row, n + column)] = re;
            embedded[(row, n + column)] = -im;
            embedded[(n + row, column)] = im;
        }
    }
    embedded.symmetrize();
    let identity = Matrix::identity(2 * n);
    let eigen = crate::scf::generalized_symmetric_eigen(&embedded, &identity)?;
    if eigen.values.iter().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "the embedded D(q) eigenproblem returned non-finite eigenvalues".to_string(),
        ));
    }
    let mut order: Vec<usize> = (0..2 * n).collect();
    order.sort_by(|&a, &b| eigen.values[a].total_cmp(&eigen.values[b]));

    let mut frequencies = Vec::with_capacity(n);
    let mut vectors = Vec::with_capacity(n);
    for pair in 0..n {
        let index_a = order[2 * pair];
        let index_b = order[2 * pair + 1];
        let a = eigen.values[index_a];
        let b = eigen.values[index_b];
        // The doubling must produce exact pairs (same check as
        // frequencies_cm), NaN-safe via the negated form.
        let scale = a.abs().max(b.abs()).max(1.0e-12);
        if !((a - b).abs() <= 1.0e-6 * scale.max(1.0e-3)) {
            return Err(GxtbError::InvalidInput(format!(
                "real-embedding eigenvalue pair {pair} split: {a:.6e} vs {b:.6e}"
            )));
        }
        let lambda = 0.5 * (a + b);
        frequencies
            .push(lambda.signum() * lambda.abs().sqrt() * crate::hessian::FREQUENCY_AU_TO_CM);
        let column_vector = |index: usize| -> Vec<f64> {
            (0..2 * n).map(|row| eigen.vectors[(row, index)]).collect()
        };
        vectors.push([column_vector(index_a), column_vector(index_b)]);
    }
    Ok(EigenModes {
        frequencies_cm: frequencies,
        vectors,
    })
}

/// Group the ascending reference frequencies into degenerate clusters (see
/// [`DEGENERACY_TOLERANCE_CM`] for the two merge rules).
fn cluster_modes(frequencies: &[f64]) -> Vec<Vec<usize>> {
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for (index, &frequency) in frequencies.iter().enumerate() {
        let merge = clusters.last().is_some_and(|cluster| {
            let previous = frequencies[cluster[cluster.len() - 1]];
            frequency - previous <= DEGENERACY_TOLERANCE_CM
                || (frequency.abs() < ACOUSTIC_SKIP_CM && previous.abs() < ACOUSTIC_SKIP_CM)
        });
        if merge {
            if let Some(cluster) = clusters.last_mut() {
                cluster.push(index);
            }
        } else {
            clusters.push(vec![index]);
        }
    }
    clusters
}

/// `‖P_cluster v‖` for one strained embedded eigenvector `v` — equals the
/// complex `|⟨u|v⟩|` for a singleton cluster and the subspace projection norm
/// for a multiplet. Using ONE member of the strained pair is exact: the
/// cluster's embedded eigenspace is invariant under the complex structure J,
/// so `‖P v‖ = ‖P (Jv)‖`.
fn cluster_overlap(reference: &EigenModes, cluster: &[usize], strained_vector: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &member in cluster {
        for basis_vector in &reference.vectors[member] {
            let mut dot = 0.0;
            for (w, v) in basis_vector.iter().zip(strained_vector.iter()) {
                dot += w * v;
            }
            sum += dot * dot;
        }
    }
    sum.clamp(0.0, 1.0).sqrt()
}

/// Assign every strained mode to a reference cluster: globally greedy in
/// descending overlap under the capacity constraint (a cluster of size m
/// accepts exactly m strained modes), then GATE every chosen overlap above
/// [`OVERLAP_MINIMUM`] — refusing, with the q point and mode named, beats
/// silently differencing a scrambled branch.
fn assign_modes(
    reference: &EigenModes,
    clusters: &[Vec<usize>],
    strained: &EigenModes,
    q: [f64; 3],
    side: &str,
) -> Result<TrackedAssignment> {
    let mode_count = strained.vectors.len();
    let mut entries = Vec::with_capacity(mode_count * clusters.len());
    for (mode, vector_pair) in strained.vectors.iter().enumerate() {
        for (cluster_index, cluster) in clusters.iter().enumerate() {
            entries.push((
                cluster_overlap(reference, cluster, &vector_pair[0]),
                mode,
                cluster_index,
            ));
        }
    }
    entries.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut capacity: Vec<usize> = clusters.iter().map(Vec::len).collect();
    let mut cluster_of: Vec<Option<usize>> = vec![None; mode_count];
    let mut overlap_of = vec![0.0f64; mode_count];
    for (overlap, mode, cluster_index) in entries {
        if cluster_of[mode].is_none() && capacity[cluster_index] > 0 {
            cluster_of[mode] = Some(cluster_index);
            overlap_of[mode] = overlap;
            capacity[cluster_index] -= 1;
        }
    }

    let mut assignment = Vec::with_capacity(mode_count);
    for (mode, assigned) in cluster_of.iter().enumerate() {
        let cluster_index = assigned.ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "internal Grüneisen tracking error at q = {q:?}: strained mode {mode} was \
                 never assigned (capacity bookkeeping broken)"
            ))
        })?;
        let overlap = overlap_of[mode];
        if !(overlap > OVERLAP_MINIMUM) {
            return Err(GxtbError::InvalidInput(format!(
                "Grüneisen mode tracking is ambiguous at q = {q:?} on the {side} spectrum: \
                 strained mode {mode} (ω = {:.3} cm⁻¹) reaches its reference cluster with \
                 overlap |⟨u|v⟩| = {overlap:.3} ≤ {OVERLAP_MINIMUM} — degenerate or crossing \
                 branches cannot be followed here, refusing rather than emitting a scrambled \
                 dω/dV (plan the mode tracking)",
                strained.frequencies_cm[mode]
            )));
        }
        assignment.push((cluster_index, overlap));
    }
    Ok(TrackedAssignment { assignment })
}

/// Per strained mode: (assigned reference cluster, tracking overlap).
struct TrackedAssignment {
    assignment: Vec<(usize, f64)>,
}

#[derive(Clone, Copy)]
struct StrainedCluster {
    mean: f64,
    worst_overlap: f64,
    stable: bool,
}

/// Mean tracked frequency (cm⁻¹) and worst overlap of the strained modes
/// assigned to one reference cluster; errors if the capacity bookkeeping ever
/// delivered the wrong count (structurally impossible, checked anyway).
fn cluster_side_stats(
    tracked: &TrackedAssignment,
    strained: &EigenModes,
    cluster_index: usize,
    expected: usize,
) -> Result<StrainedCluster> {
    let mut stable = true;
    let mut sum = 0.0;
    let mut count = 0usize;
    let mut worst_overlap = 1.0f64;
    for (mode, &(assigned_cluster, overlap)) in tracked.assignment.iter().enumerate() {
        if assigned_cluster == cluster_index {
            stable &= strained.frequencies_cm[mode] > 0.;
            sum += strained.frequencies_cm[mode];
            count += 1;
            worst_overlap = worst_overlap.min(overlap);
        }
    }
    if count != expected {
        return Err(GxtbError::InvalidInput(format!(
            "internal Grüneisen tracking error: cluster {cluster_index} received {count} \
             strained modes, expected {expected}"
        )));
    }
    Ok(StrainedCluster {
        mean: sum / count as f64,
        worst_overlap,
        stable,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::periodic::Lattice;
    use crate::phonon::dynmat::frequencies_cm;

    /// H-atom chain along x in a 3 × 30 × 30 bohr box (the dynmat test
    /// pattern; volume 2700 bohr³).
    fn chain_primitive() -> Molecule {
        Molecule::new(
            vec![Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            }],
            0,
        )
        .expect("chain")
        .with_cell(
            Lattice::new([[3.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]]).expect("cell"),
        )
    }

    /// Nearest-neighbour axis springs `(kx, ky, kz)` on a `cells`-site torus:
    /// `Φ(0) = diag(2k)`, `Φ(±1) = diag(−k)` — three decoupled monatomic
    /// chains with `ω_α(q) = 2√(k_α/m)|sin πq|`.
    fn axis_spring_fc(cells: usize, springs: [f64; 3]) -> ForceConstants {
        let mut blocks = vec![Matrix::zeros(3, 3); cells];
        for (axis, &spring) in springs.iter().enumerate() {
            blocks[0][(axis, axis)] = 2.0 * spring;
            blocks[1][(axis, axis)] = -spring;
            blocks[cells - 1][(axis, axis)] = -spring;
        }
        ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 1,
            blocks,
            translation_invariance: Some(0.0),
            symmetrization_residual: None,
            converged: true,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn unstable_strained_members_exclude_the_whole_degenerate_cluster() {
        let primitive = chain_primitive();
        let volume = primitive.cell().unwrap().volume();
        let mass = crate::hessian::atomic_mass(1).unwrap();
        let spring = mass * (10.0 / (2.0 * crate::hessian::FREQUENCY_AU_TO_CM)).powi(2);
        let fc = |s: f64, y: f64| {
            axis_spring_fc(4, [spring * (1.0 + 1000.0 * s), spring * y, spring * 9.])
        };
        let run = |minus, reference, plus, h| {
            mode_gruneisen_from_force_constants(
                &minus,
                &reference,
                &plus,
                &primitive,
                volume,
                h,
                &[[0.5, 0., 0.]],
            )
            .unwrap()
        };
        for sign in [-1., 1.] {
            let h = 0.002;
            let result = run(fc(-sign * h, 1.), fc(0., 1.), fc(sign * h, 1.), h);
            for mode in &result.q_points[0].modes[..2] {
                assert_eq!(mode.gruneisen, None);
                assert_eq!(
                    mode.skip_reason,
                    Some(SkipReason::UnstableUnderStrain {
                        minus: sign > 0.,
                        plus: sign < 0.
                    })
                );
            }
            assert_eq!(thermal_expansion(&result, 0.1, volume, &[300.]), vec![0.]);
        }
        let mut previous: Option<f64> = None;
        for h in [0.0001, 0.00005, 0.000025, 0.0000125] {
            let result = run(fc(-h, 4.), fc(0., 4.), fc(h, 4.), h);
            let gamma = result.q_points[0].modes[0].gruneisen.unwrap();
            let error = (gamma + 1000. / 6.).abs();
            if let Some(prev) = previous {
                assert!((3.98..4.03).contains(&(prev / error)));
            }
            previous = Some(error);
        }
    }

    #[test]
    fn every_strain_keeps_the_reference_spin_and_labels_failed_force_constants() {
        let base = chain_primitive();
        let triplet = Molecule::with_charge_and_multiplicity(
            vec![Atom {
                atomic_number: 7,
                position: [0.1, 0.2, 0.3],
            }],
            1,
            3,
        )
        .unwrap()
        .with_cell(base.cell().unwrap().clone());
        for scale in [0.99, 1., 1.01] {
            let moved = uniformly_dilated(&triplet, scale).unwrap();
            assert_eq!(moved.spin_multiplicity(), 3);
            assert_eq!(moved.total_charge(), 1);
            assert!(
                (moved.cell().unwrap().volume() / base.cell().unwrap().volume() - scale.powi(3))
                    .abs()
                    < 1e-14
            );
        }
        for (i, label) in ["negative strain", "zero strain", "positive strain"]
            .iter()
            .enumerate()
        {
            let mut sets = std::array::from_fn::<_, 3, _>(|_| axis_spring_fc(4, [1., 2., 3.]));
            sets[i].converged = false;
            sets[i].warnings.push("CP-SCF residual 0.125".into());
            let err = mode_gruneisen_from_force_constants(
                &sets[0],
                &sets[1],
                &sets[2],
                &base,
                base.cell().unwrap().volume(),
                0.01,
                &[[0.25, 0., 0.]],
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains(label) && err.contains("unconverged") && err.contains("0.125"),
                "{err}"
            );
        }
    }

    /// GATE (a): closed-form γ on the monatomic chain, no SCF anywhere.
    ///
    /// Derivation: apply `k(V) = k₀(1+e)^{−n}` by hand to the ±e sets. With
    /// `V = V₀(1+e)³` this is `k ∝ V^{−n/3}`, and `ω(q) = 2√(k/m)|sin πq| ∝
    /// k^{1/2} ∝ V^{−n/6}`, so
    ///
    ///   γ = −d ln ω / d ln V = n/6   (exactly, for every q and mass).
    ///
    /// The central FD in V carries an O(e²) RELATIVE error (for n = 3 the
    /// series gives γ_FD = (n/6)(1 + 9/8·e²), i.e. 2.25e-6 absolute at
    /// e = 2e-3) — the 1e-4 tolerance is ~40× above that and still 3 orders
    /// below any tracking mistake, which flips γ by O(1).
    #[test]
    fn the_chain_gamma_matches_the_closed_form() {
        let primitive = chain_primitive();
        let cells = 8usize;
        let k0 = 0.2; // Eh/bohr²
        let n = 3.0;
        let e = 2.0e-3;
        let scale = |strain: f64| k0 * (1.0 + strain).powf(-n);
        let fc_minus = axis_spring_fc(cells, [scale(-e), 0.0, 0.0]);
        let fc_reference = axis_spring_fc(cells, [k0, 0.0, 0.0]);
        let fc_plus = axis_spring_fc(cells, [scale(e), 0.0, 0.0]);
        let volume = primitive.cell().expect("cell").volume();
        let q_list = [
            [0.0, 0.0, 0.0],
            [0.125, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.5, 0.0, 0.0],
        ];
        let result = mode_gruneisen_from_force_constants(
            &fc_minus,
            &fc_reference,
            &fc_plus,
            &primitive,
            volume,
            e,
            &q_list,
        )
        .expect("gruneisen");
        assert_eq!(result.q_points.len(), q_list.len());

        // Non-vacuity of the eigenpair variant: its frequencies must equal
        // dynmat's frequencies_cm (sorted ascending) bit-for-bit-ish.
        for q_point in &result.q_points {
            let mut expected = frequencies_cm(
                &dynamical_matrix(&fc_reference, &primitive, q_point.q).expect("D(q)"),
            )
            .expect("frequencies");
            expected.sort_by(|a, b| a.total_cmp(b));
            for (mode, want) in q_point.modes.iter().zip(expected.iter()) {
                assert!(
                    (mode.frequency_cm - want).abs() < 1.0e-9 * (1.0 + want.abs()),
                    "eigenpair variant disagrees with frequencies_cm: {} vs {want}",
                    mode.frequency_cm
                );
            }
        }

        for q_point in &result.q_points {
            if q_point.q == [0.0, 0.0, 0.0] {
                // Γ: every branch is acoustic/zero — all skipped, none NaN.
                for mode in &q_point.modes {
                    assert_eq!(mode.gruneisen, None);
                    assert_eq!(mode.skip_reason, Some(SkipReason::AcousticNearZero));
                    assert!(mode.frequency_cm.is_finite());
                }
                continue;
            }
            // One real x-branch (the stiffest mode) + two zero transverse
            // branches (skipped off-Γ too: their ω is identically zero).
            let real: Vec<&GruneisenMode> = q_point
                .modes
                .iter()
                .filter(|mode| mode.gruneisen.is_some())
                .collect();
            assert_eq!(
                real.len(),
                1,
                "exactly one live branch at q = {:?}",
                q_point.q
            );
            let gamma = real[0].gruneisen.expect("gamma");
            assert!(
                (gamma - n / 6.0).abs() < 1.0e-4,
                "q = {:?}: γ = {gamma:.8} vs closed form {}",
                q_point.q,
                n / 6.0
            );
            assert!(
                real[0].overlap_minus > 0.999 && real[0].overlap_plus > 0.999,
                "clean tracking must be ~exact, got {} / {}",
                real[0].overlap_minus,
                real[0].overlap_plus
            );
            for mode in &q_point.modes {
                if mode.gruneisen.is_none() {
                    assert_eq!(mode.skip_reason, Some(SkipReason::AcousticNearZero));
                }
            }
        }
    }

    /// Degenerate branches: equal springs on all three axes make every q a
    /// 3-fold multiplet — subspace tracking must accept it (any basis of the
    /// degenerate eigenspace is legitimate) and hand every member the shared
    /// closed-form γ = n/6.
    #[test]
    fn degenerate_branches_share_the_cluster_gamma() {
        let primitive = chain_primitive();
        let cells = 8usize;
        let k0 = 0.2;
        let n = 3.0;
        let e = 2.0e-3;
        let scale = |strain: f64| k0 * (1.0 + strain).powf(-n);
        let fc_minus = axis_spring_fc(cells, [scale(-e); 3]);
        let fc_reference = axis_spring_fc(cells, [k0; 3]);
        let fc_plus = axis_spring_fc(cells, [scale(e); 3]);
        let volume = primitive.cell().expect("cell").volume();
        let result = mode_gruneisen_from_force_constants(
            &fc_minus,
            &fc_reference,
            &fc_plus,
            &primitive,
            volume,
            e,
            &[[0.25, 0.0, 0.0]],
        )
        .expect("gruneisen");
        let modes = &result.q_points[0].modes;
        assert_eq!(modes.len(), 3);
        for mode in modes {
            assert_eq!(mode.cluster_size, 3, "the multiplet must be clustered");
            let gamma = mode.gruneisen.expect("degenerate modes still get γ");
            assert!(
                (gamma - n / 6.0).abs() < 1.0e-4,
                "degenerate γ = {gamma:.8} vs {}",
                n / 6.0
            );
            assert!(mode.overlap_minus > 0.999 && mode.overlap_plus > 0.999);
        }
    }

    /// GATE (b): mode-tracking non-vacuity. Two branches CROSS inside the
    /// strain window: `k_x(e) = k_x0(1+e)^{−6}` (γ_x = +1) starts just below
    /// `k_y(e) = k_y0(1+e)^{+6}` (γ_y = −1) at e = 0 but overtakes it at
    /// e = −2e-3, so sort-order pairing hands the x reference the y strained
    /// frequency at −e and produces a grossly wrong slope; eigenvector
    /// tracking (the branches are exactly x̂- and ŷ-polarized) keeps them
    /// straight. The crossing premise is ASSERTED, so the fixture cannot go out of date
    /// into a vacuous one.
    #[test]
    fn overlap_tracking_survives_a_branch_crossing_where_sort_order_scrambles() {
        let primitive = chain_primitive();
        let cells = 8usize;
        let e = 2.0e-3;
        let kx0 = 0.2 * (1.0 - 0.005);
        let ky0 = 0.2 * (1.0 + 0.005);
        let kz0 = 0.05; // spectator branch, far away, γ_z = 0
        let nx = 6.0;
        let ny = -6.0;
        let springs = |strain: f64| {
            [
                kx0 * (1.0 + strain).powf(-nx),
                ky0 * (1.0 + strain).powf(-ny),
                kz0,
            ]
        };
        let fc_minus = axis_spring_fc(cells, springs(-e));
        let fc_reference = axis_spring_fc(cells, springs(0.0));
        let fc_plus = axis_spring_fc(cells, springs(e));
        let q = [0.5, 0.0, 0.0];

        // The crossing premise: ascending order at −e differs from the
        // reference ascending order (x above y at −e, below at 0 and +e).
        let sorted = |fc: &ForceConstants| -> Vec<f64> {
            let mut f = frequencies_cm(&dynamical_matrix(fc, &primitive, q).expect("D(q)"))
                .expect("frequencies");
            f.sort_by(|a, b| a.total_cmp(b));
            f
        };
        let reference_sorted = sorted(&fc_reference);
        let minus_sorted = sorted(&fc_minus);
        let plus_sorted = sorted(&fc_plus);
        let mass = crate::hessian::atomic_mass(1).expect("mass");
        let omega = |k: f64| {
            2.0 * (k / mass).sqrt()
                * (std::f64::consts::PI * 0.5).sin().abs()
                * crate::hessian::FREQUENCY_AU_TO_CM
        };
        let omega_x0 = omega(kx0);
        let omega_y0 = omega(ky0);
        assert!(
            omega_x0 < omega_y0 && omega(springs(-e)[0]) > omega(springs(-e)[1]),
            "fixture out of date: the branches no longer cross inside the strain window"
        );

        // What naive sort-order matching WOULD produce for the x branch
        // (reference index 1 ascending: z < x < y): a slope contaminated by
        // the y branch at −e.
        let volume = primitive.cell().expect("cell").volume();
        let volume_minus = volume * (1.0 - e).powi(3);
        let volume_plus = volume * (1.0 + e).powi(3);
        let naive_gamma_x = -(volume / reference_sorted[1]) * (plus_sorted[1] - minus_sorted[1])
            / (volume_plus - volume_minus);

        let result = mode_gruneisen_from_force_constants(
            &fc_minus,
            &fc_reference,
            &fc_plus,
            &primitive,
            volume,
            e,
            &[q],
        )
        .expect("gruneisen");
        let modes = &result.q_points[0].modes;
        assert_eq!(modes.len(), 3);
        // Ascending reference order: z (≈2290), x (≈4550), y (≈4600).
        let gamma_z = modes[0].gruneisen.expect("z");
        let gamma_x = modes[1].gruneisen.expect("x");
        let gamma_y = modes[2].gruneisen.expect("y");
        // Closed forms (γ = n/6, FD error O(e²) ≈ 1e-5 — see gate (a)).
        assert!((gamma_z).abs() < 1.0e-4, "γ_z = {gamma_z:.6} vs 0");
        assert!((gamma_x - 1.0).abs() < 1.0e-3, "γ_x = {gamma_x:.6} vs +1");
        assert!((gamma_y + 1.0).abs() < 1.0e-3, "γ_y = {gamma_y:.6} vs −1");
        for mode in modes {
            assert!(mode.overlap_minus > 0.999 && mode.overlap_plus > 0.999);
        }
        // …and the naive pairing is demonstrably wrong (measured ≈ +0.42
        // against the true +1), so this gate cannot pass vacuously.
        assert!(
            (naive_gamma_x - gamma_x).abs() > 0.3,
            "sort-order matching gives {naive_gamma_x:.4} ≈ tracked {gamma_x:.4}; the \
             crossing fixture no longer discriminates"
        );
    }

    /// Ambiguous tracking must REFUSE with a typed error naming q and the
    /// mode: the strained sets carry springs along (1,1,1)/√3 only, whose
    /// live eigenvector overlaps each of the three well-separated reference
    /// axis branches at 1/√3 ≈ 0.577 < 0.6.
    #[test]
    fn ambiguous_tracking_is_refused_with_a_named_error() {
        let primitive = chain_primitive();
        let cells = 8usize;
        let fc_reference = axis_spring_fc(cells, [0.2, 0.3, 0.4]);
        let projector_fc = || {
            let u = [1.0, 1.0, 1.0].map(|c: f64| c / 3.0f64.sqrt());
            let k = 0.3;
            let mut blocks = vec![Matrix::zeros(3, 3); cells];
            for row in 0..3 {
                for column in 0..3 {
                    let p = u[row] * u[column];
                    blocks[0][(row, column)] = 2.0 * k * p;
                    blocks[1][(row, column)] = -k * p;
                    blocks[cells - 1][(row, column)] = -k * p;
                }
            }
            ForceConstants {
                replication: [cells, 1, 1],
                primitive_atoms: 1,
                blocks,
                translation_invariance: Some(0.0),
                symmetrization_residual: None,
                converged: true,
                warnings: Vec::new(),
            }
        };
        let volume = primitive.cell().expect("cell").volume();
        let error = mode_gruneisen_from_force_constants(
            &projector_fc(),
            &fc_reference,
            &projector_fc(),
            &primitive,
            volume,
            2.0e-3,
            &[[0.5, 0.0, 0.0]],
        )
        .expect_err("must refuse");
        match error {
            GxtbError::InvalidInput(message) => {
                assert!(
                    message.contains("q = ") && message.contains("mode"),
                    "the refusal must name the q point and the mode: {message}"
                );
                assert!(
                    message.contains("overlap"),
                    "the refusal must report the failing overlap: {message}"
                );
            }
            other => panic!("expected InvalidInput, got {other}"),
        }
    }

    /// GATE (c): Einstein c_v limits in closed form. High-T: c_v → k_B with
    /// relative deviation x²/12; low-T: exponential suppression to numerical
    /// zero; and the exact value k_B·e/(e−1)² at x = 1.
    #[test]
    fn einstein_heat_capacity_limits_are_exact() {
        let kb = 3.166808578545117e-06; // Eh/K, restated independently
        // T → ∞ (x ≈ 1.4e-5 ⇒ deviation ~1.7e-11·k_B).
        let classical = einstein_heat_capacity(1000.0, 1.0e8);
        assert!(
            (classical - kb).abs() < 1.0e-9 * kb,
            "high-T limit: {classical:.6e} vs k_B = {kb:.6e}"
        );
        // T → 0 (x ≈ 1439 ⇒ c_v ~ k_B·x²e^{−x}, astronomically small, and
        // NEVER NaN).
        let frozen = einstein_heat_capacity(1000.0, 1.0);
        assert!(
            frozen.is_finite() && (0.0..1.0e-30).contains(&frozen),
            "low-T limit: {frozen:.3e}"
        );
        assert_eq!(einstein_heat_capacity(1000.0, 0.0), 0.0, "T = 0 exactly");
        // x = 1: pick ω so that ħω = k_B·T at T = 300 K.
        let t = 300.0;
        let omega_cm = kb * t * 219_474.631_363_2;
        let have = einstein_heat_capacity(omega_cm, t);
        let e = std::f64::consts::E;
        let want = kb * e / ((e - 1.0) * (e - 1.0));
        assert!(
            (have - want).abs() < 1.0e-10 * want,
            "x = 1: {have:.10e} vs closed form {want:.10e}"
        );
        // Extreme-T total-function checks: no NaN from underflow either way.
        assert_eq!(einstein_heat_capacity(1000.0, 1.0e-8), 0.0);
        let huge = einstein_heat_capacity(1.0e-3, 1.0e300);
        assert!(huge.is_finite() && (huge - kb).abs() < 1.0e-6 * kb);
    }

    /// The Grüneisen identity gate: α(T) from [`thermal_expansion`] must (i)
    /// carry the sign of the c_v-weighted γ average at every T, and (ii)
    /// reach the closed-form classical limit `α_∞ = k_B·Σγ/(3 B V N_q)` as
    /// T → ∞, where the sum runs over the live (unskipped) modes.
    #[test]
    fn the_qha_identity_holds_in_the_classical_limit() {
        let primitive = chain_primitive();
        let cells = 8usize;
        let k0 = 0.2;
        let n = 3.0;
        let e = 2.0e-3;
        let scale = |strain: f64| k0 * (1.0 + strain).powf(-n);
        let fc_minus = axis_spring_fc(cells, [scale(-e), 0.0, 0.0]);
        let fc_reference = axis_spring_fc(cells, [k0, 0.0, 0.0]);
        let fc_plus = axis_spring_fc(cells, [scale(e), 0.0, 0.0]);
        let volume = primitive.cell().expect("cell").volume();
        let q_list = [
            [0.125, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.375, 0.0, 0.0],
            [0.5, 0.0, 0.0],
        ];
        let result = mode_gruneisen_from_force_constants(
            &fc_minus,
            &fc_reference,
            &fc_plus,
            &primitive,
            volume,
            e,
            &q_list,
        )
        .expect("gruneisen");

        let bulk_modulus = 1.0e-2; // Eh/bohr³ (arbitrary but positive)
        let kb = 3.166808578545117e-06; // Eh/K
        let live: usize = result
            .q_points
            .iter()
            .map(|qp| qp.modes.iter().filter(|m| m.gruneisen.is_some()).count())
            .sum();
        assert_eq!(live, q_list.len(), "one live branch per q on this fixture");

        // (ii) classical limit: every live γ is n/6 = 0.5 here, so
        // α_∞ = k_B·(live/N_q)·0.5/(3 B V). Tolerance 1e-5 relative: the γ
        // the sum uses carries the FD's O(e²) bias (9/8·e² = 4.5e-6 relative
        // at e = 2e-3, measured 4.6e-6 — see gate (a)); anything structural
        // is orders larger.
        let alpha = thermal_expansion(&result, bulk_modulus, volume, &[1.0e9, 300.0, 1.0]);
        let expected_classical =
            kb * (live as f64 / q_list.len() as f64) * (n / 6.0) / (3.0 * bulk_modulus * volume);
        assert!(
            (alpha[0] - expected_classical).abs() < 1.0e-5 * expected_classical,
            "α(T→∞) = {:.6e} vs closed form {expected_classical:.6e}",
            alpha[0]
        );

        // (i) sign consistency: all γ > 0 ⇒ α > 0 at any T where some mode is
        // thermally active, and never negative. At T = 1 K every live branch
        // of this fixture sits above 1000 cm⁻¹, so c_v underflows to exactly
        // zero and α = 0 is the CORRECT limit — hence ≥, not >.
        assert!(
            alpha[1] > 0.0 && alpha[2] >= 0.0,
            "sign(α) must follow sign(Σ c_v γ)"
        );
        let mut weighted = 0.0;
        for q_point in &result.q_points {
            for mode in &q_point.modes {
                if let Some(gamma) = mode.gruneisen {
                    weighted += einstein_heat_capacity(mode.frequency_cm, 300.0) * gamma;
                }
            }
        }
        let identity = weighted / (q_list.len() as f64 * 3.0 * bulk_modulus * volume);
        assert!(
            (alpha[1] - identity).abs() <= f64::EPSILON * identity.abs().max(1.0e-300) * 4.0,
            "α(300 K) = {:.8e} disagrees with the independently summed identity {identity:.8e}",
            alpha[1]
        );
        // Monotone onset: α(1 K) ≪ α(300 K) on a stiff spectrum.
        assert!(alpha[2] < alpha[1]);
    }

    /// Input validation is NaN-safe and typed.
    #[test]
    fn invalid_inputs_are_refused() {
        let primitive = chain_primitive();
        let fc = axis_spring_fc(4, [0.2, 0.0, 0.0]);
        let volume = primitive.cell().expect("cell").volume();
        for bad_step in [0.0, -1.0e-3, 0.5, f64::NAN] {
            let error = mode_gruneisen_from_force_constants(
                &fc,
                &fc,
                &fc,
                &primitive,
                volume,
                bad_step,
                &[[0.0; 3]],
            )
            .expect_err("bad step");
            assert!(error.to_string().contains("strain step"), "{error}");
        }
        for bad_volume in [0.0, -2700.0, f64::NAN] {
            let error = mode_gruneisen_from_force_constants(
                &fc,
                &fc,
                &fc,
                &primitive,
                bad_volume,
                2.0e-3,
                &[[0.0; 3]],
            )
            .expect_err("bad volume");
            assert!(error.to_string().contains("volume"), "{error}");
        }
        let error =
            mode_gruneisen_from_force_constants(&fc, &fc, &fc, &primitive, volume, 2.0e-3, &[])
                .expect_err("empty q list");
        assert!(error.to_string().contains("q list"), "{error}");
        let mismatched = axis_spring_fc(8, [0.2, 0.0, 0.0]);
        let error = mode_gruneisen_from_force_constants(
            &mismatched,
            &fc,
            &fc,
            &primitive,
            volume,
            2.0e-3,
            &[[0.0; 3]],
        )
        .expect_err("mismatched replication");
        assert!(
            matches!(error, GxtbError::DimensionMismatch { .. }),
            "{error}"
        );
    }
}

// ---------------------------------------------------------------------------
// Report (design §11c (the surface-wiring backlog)): the `--gruneisen` narration, including the QHA
// α(T) table, as a library result type.
// ---------------------------------------------------------------------------

/// The quasi-harmonic linear thermal-expansion table, when a bulk modulus was
/// supplied. `alpha[i]` is the LINEAR coefficient at `temperatures[i]` (1/K);
/// the volumetric coefficient is `3·alpha`. Modes skipped by the tracker
/// contribute zero.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalExpansionTable {
    /// Temperatures the table was evaluated at (K).
    pub temperatures: Vec<f64>,
    /// Linear expansion coefficient at each temperature (1/K).
    pub alpha: Vec<f64>,
    /// The bulk modulus that was supplied (GPa).
    pub bulk_modulus_gpa: f64,
}

/// A `--gruneisen` run: the per-mode parameters, the optional QHA table, and
/// the narration.
#[derive(Clone, Debug)]
pub struct GruneisenReport {
    /// Per-q, per-mode Grüneisen parameters and the tracking overlaps.
    pub result: GruneisenResult,
    /// The QHA α(T) table, present only when a bulk modulus was supplied.
    pub thermal_expansion: Option<ThermalExpansionTable>,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// Warnings collected from the three strained force-constant calculations.
    pub warnings: Vec<String>,
}

/// The temperatures the CLI's QHA table is evaluated at.
pub const REPORT_TEMPERATURES_K: [f64; 5] = [100.0, 200.0, 298.15, 400.0, 500.0];

/// Mode Grüneisen parameters on every commensurate q of the BvK grid, with the
/// narration and the optional QHA α(T) table.
///
/// `bulk_modulus_gpa` switches the thermal-expansion table on; without it the
/// report says so rather than silently omitting it. Three analytic supercell
/// Hessians at uniform dilation −e/0/+e, with eigenvector-overlap mode
/// tracking; modes the tracker cannot follow are reported with a
/// [`SkipReason`] instead of a made-up γ.
pub fn gruneisen_report(
    calculator: &crate::calculator::GxtbCalculator,
    primitive: &Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    replication: [usize; 3],
    bulk_modulus_gpa: Option<f64>,
) -> Result<GruneisenReport> {
    if primitive.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "--gruneisen needs periodic input (a cell); molecular anharmonicity is the \
             --anharm track"
                .to_string(),
        ));
    }
    let [n1, n2, n3] = replication;
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "gruneisen: [{n1} x {n2} x {n3}] BvK supercell — three analytic supercell \
         Hessians at uniform dilation -e/0/+e (e = {:.1e}, positions scaled with the \
         cell); gamma = -(V/omega) domega/dV, dimensionless",
        DEFAULT_VOLUME_STRAIN_STEP
    ));
    let gruneisen_options = GruneisenOptions::new(replication);
    let mut q_list = Vec::with_capacity(n1 * n2 * n3);
    for c1 in 0..n1 {
        for c2 in 0..n2 {
            for c3 in 0..n3 {
                q_list.push([
                    c1 as f64 / n1 as f64,
                    c2 as f64 / n2 as f64,
                    c3 as f64 / n3 as f64,
                ]);
            }
        }
    }
    let result = mode_gruneisen(
        calculator,
        primitive,
        scf_options,
        &gruneisen_options,
        &q_list,
    )?;
    for line in &result.warnings {
        log.warn(line.clone());
    }
    for q_point in &result.q_points {
        log.say(format!(
            "gruneisen: q = ({:6.3}, {:6.3}, {:6.3})",
            q_point.q[0], q_point.q[1], q_point.q[2]
        ));
        for mode in &q_point.modes {
            if let Some(gamma) = mode.gruneisen {
                log.say(format!(
                    "gruneisen:   omega = {:9.2} cm^-1  gamma = {gamma:8.4}  \
                     (tracking overlap {:.3}/{:.3})",
                    mode.frequency_cm, mode.overlap_minus, mode.overlap_plus
                ));
            } else if let Some(reason) = mode.skip_reason {
                log.say(format!(
                    "gruneisen:   omega = {:9.2} cm^-1  skipped: {reason}",
                    mode.frequency_cm
                ));
            }
        }
    }
    let table = if let Some(gpa) = bulk_modulus_gpa {
        let bulk_modulus = gpa / crate::elastic::EH_PER_BOHR3_TO_GPA; // Eh/bohr^3
        let temperatures = REPORT_TEMPERATURES_K;
        let alpha = thermal_expansion(&result, bulk_modulus, result.volume, &temperatures);
        log.say(format!(
            "gruneisen: QHA LINEAR thermal expansion (1/K; volumetric = 3x), \
             B = {gpa} GPa, Einstein c_v per mode; skipped modes contribute zero"
        ));
        for (temperature, value) in temperatures.iter().zip(alpha.iter()) {
            log.say(format!(
                "gruneisen:   T = {temperature:7.2} K  alpha = {value:.6e} 1/K"
            ));
        }
        Some(ThermalExpansionTable {
            temperatures: temperatures.to_vec(),
            alpha,
            bulk_modulus_gpa: gpa,
        })
    } else {
        log.say("gruneisen: pass --gruneisen-bulk-modulus B_GPA to add the QHA alpha(T) table");
        None
    };
    let (messages, warnings) = log.into_parts();
    Ok(GruneisenReport {
        result,
        thermal_expansion: table,
        messages,
        warnings,
    })
}
